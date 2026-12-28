from io import BytesIO
import json
import sys
from types import SimpleNamespace
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

import server
import worker


def photo(name, color="navy"):
    data = BytesIO()
    Image.new("RGB", (640, 480), color).save(data, format="PNG")
    return "images", (name, data.getvalue(), "image/png")


@pytest.fixture
def client(monkeypatch, tmp_path):
    class Process:
        stopped = False

        def terminate(self):
            self.stopped = True

        def poll(self):
            return 1 if self.stopped else None

        def wait(self):
            assert self.stopped

    def launch(runner, folder):
        runner.folder = folder
        runner.process = Process()

    monkeypatch.setattr(server, "RUNS", tmp_path)
    monkeypatch.setattr(server, "runner", server.Runner())
    monkeypatch.setattr(server.Runner, "launch", launch)
    with TestClient(server.app, base_url="http://127.0.0.1:7860") as browser:
        yield browser


def test_exclusive_run_cancel_and_resume(client):
    files = [photo("a.png"), photo("b.png")]
    job = client.post("/api/jobs", files=files).json()
    assert job["status"] == "queued"
    assert job["settings"]["quality"] == "standard"
    url = "/api/jobs/" + job["id"]
    assert client.get(url).json() == job
    assert client.get(url + "/export.zip").status_code == 409
    assert client.post("/api/jobs", files=files).status_code == 409
    assert client.delete(url).json()["status"] == "cancelled"
    assert client.post("/api/jobs", files=files).status_code == 202
    assert client.get(url).json()["status"] == "cancelled"


@pytest.mark.parametrize("graph", ["sequential", "revisits"])
def test_graph_setting(client, graph):
    response = client.post("/api/jobs", files=[photo(f"{i}.png") for i in range(13)],
                           data={"settings": json.dumps({"graph": graph})})
    assert response.status_code == 202 and response.json()["settings"]["graph"] == graph


@pytest.mark.parametrize("quality", ["draft", "standard", "high", "unknown"])
def test_quality_setting(client, quality):
    response = client.post("/api/jobs", files=[photo("a.png"), photo("b.png")],
                           data={"settings": json.dumps({"quality": quality})})
    if quality == "unknown":
        assert response.status_code == 400
    else:
        assert response.status_code == 202
        job = response.json()
        assert client.get("/api/jobs/" + job["id"]).json()["settings"]["quality"] == quality


def test_reject_invalid_uploads(client, tmp_path):
    valid = photo("a.png")
    for bad in [photo("A.png"), photo("../b.png"), photo("a b.png"),
                photo("b.dll"), ("images", ("b.jpg", b"oops"))]:
        assert client.post("/api/jobs", files=[valid, bad]).status_code == 400
    assert not list(tmp_path.iterdir())
    assert client.post("/api/jobs", files=[valid], headers={"Origin": "https://foo.org"}).status_code == 403


def test_unconnected_input_reports_failure(client, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "engine", SimpleNamespace(reconstruct=lambda *_: []))
    job = client.post("/api/jobs", files=[photo("a.png"), photo("b.png")]).json()
    with pytest.raises(SystemExit) as stopped:
        worker.run(tmp_path / job["id"])
    assert stopped.value.code == 1
    status = client.get("/api/jobs/" + job["id"]).json()
    assert status["status"] == "failed" and "overlap" in status["error"]
    assert status["result"] is None


def test_worker_export_and_preview(client, tmp_path, monkeypatch):
    # Exercise everything after network inference, including native COLMAP BA.
    rng = np.random.default_rng(42)
    xyz = rng.uniform([-0.7, -0.5, 3.0], [0.7, 0.5, 6.0], (100, 3))
    poses = np.stack([np.eye(4)] * 3)
    poses[:, 0, 3] = [-0.5, 0, 0.5]
    poses[1, 1, 3] = 0.2
    K = np.stack([np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]])] * 3)
    pixels = (xyz[None] - poses[:, None, :3, 3]) @ K.transpose(0, 2, 1)
    pixels = pixels[:, :, :2] / pixels[:, :, 2:]
    component = dict(indices=[0, 1, 2], K=K, c2w=poses, versions={"model": "synthetic"},
                     dense_xyz=np.tile(xyz, (3, 1)), dense_view=np.repeat(np.arange(3), 100),
                     dense_rgb=rng.integers(0, 256, (300, 3), dtype=np.uint8),
                     matches={(i, j): np.column_stack((pixels[i], pixels[j]))
                              for i, j in [(0, 1), (0, 2), (1, 2)]})
    monkeypatch.setitem(sys.modules, "engine", SimpleNamespace(reconstruct=lambda *_: [component]))
    files = [photo("A-b.PNG"), photo("á.png", "coral"), photo("c.png", "gray")]
    job = client.post("/api/jobs", files=files).json()
    worker.run(tmp_path / job["id"])
    result = client.get("/api/jobs/" + job["id"]).json()["result"]
    info = result["components"][0]
    assert info["up_axis"] == "+Z" and info["vertical_estimate"] == "photo orientation"
    for cam in info["cameras"]:
        corners = np.array(cam["corners"])
        assert corners[0, 2] > corners[3, 2]
    assert len(info["cameras"]) == 3 and info["dense_export"]
    assert len(client.get(info["preview_url"]).content) == 300 * 16
    with ZipFile(BytesIO(client.get(result["download_url"]).content)) as archive:
        for _, (name, raw, _) in files:
            assert archive.read("export/images/" + name) == raw
        assert archive.read("export/dense.ply").startswith(b"ply\n")
        for name in ("cameras.txt", "images.txt", "points3D.txt"):
            assert archive.read("export/sparse/0/" + name)
        metadata = json.loads(archive.read("export/export.json"))
        assert metadata["versions"]["MASt3R Studio"] == server.VERSION
        assert metadata["settings"]["quality"] == "standard"
        assert metadata["input_photos"] == metadata["photos_registered"] == job["names"]
        assert metadata["mean_reprojection_error_px"] < 1e-4


def test_photo_limits(client, monkeypatch):
    sequential = {"settings": json.dumps({"graph": "sequential"})}
    many = [photo(f"{i}.png") for i in range(server.MAX_PHOTOS + 1)]
    assert client.post("/api/jobs", files=many, data=sequential).status_code == 400
    assert client.post("/api/jobs", files=many[:13]).status_code == 400
    response = client.post("/api/jobs", files=many[:-1], data=sequential)
    assert response.status_code == 202
    assert len(response.json()["names"]) == 400


def test_reject_when_disk_is_too_small(client, tmp_path, monkeypatch):
    monkeypatch.setattr(server.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * server.MIB))
    response = client.post("/api/jobs", files=[photo("a.png"), photo("b.png")])
    assert response.status_code == 507 and "disk space" in response.json()["detail"]
    assert not list(tmp_path.iterdir())


def test_status_read_retries_while_file_is_replaced(tmp_path, monkeypatch):
    server.save_state(tmp_path, {"status": "running"})
    read, calls = server.Path.read_text, []

    def busy(path, *args, **kwargs):
        calls.append(path)
        if len(calls) < 4:
            raise PermissionError(13, "Permission denied")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(server.Path, "read_text", busy)
    assert server.load_state(tmp_path) == {"status": "running"} and len(calls) == 4

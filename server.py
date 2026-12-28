"""Loopback web app. Each reconstruction owns a process and a persistent run folder."""

import argparse
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
STATIC = ROOT / "static"
VERSION = "1.0.0"
MIB = 1024**2
MAX_PHOTOS = 400
MAX_COMPLETE = 12
MAX_UPLOAD = 8 * 1024 * MIB
ACTIVE = {"queued", "running"}


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    graph: Literal["complete", "sequential", "revisits"] = "complete"
    quality: Literal["draft", "standard", "high"] = "standard"
    shared_intrinsics: StrictBool = True
    device: Literal["auto", "cpu"] = "auto"


def save_state(folder: Path, state: dict) -> None:
    # Polling clients must never read a partial JSON document.
    tmp = folder / "status.tmp"
    tmp.write_text(json.dumps(state, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    # A failed write would end the whole run, so wait several seconds for readers.
    for attempt in range(200):
        try:
            tmp.replace(folder / "status.json")
            return
        except PermissionError:
            if attempt == 199:
                raise
            time.sleep(0.025)


def load_state(folder: Path) -> dict:
    # Windows denies access for an instant while save_state replaces the file.
    for attempt in range(40):
        try:
            return json.loads((folder / "status.json").read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.025)


class Runner:
    """Keep the GPU exclusive. Cancelling also releases native CUDA and Ceres memory."""

    def __init__(self):
        self.lock = threading.Lock()
        self.process: subprocess.Popen | None = None
        self.folder: Path | None = None

    def busy(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def launch(self, folder: Path) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with (folder / "worker.log").open("wb") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-u", str(ROOT / "worker.py"), str(folder)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=flags, env={**os.environ, "PYTHONUTF8": "1"},
            )
        self.folder = folder

    def cancel(self, folder: Path) -> None:
        if self.folder == folder and self.busy():
            self.process.terminate()
            self.process.wait()
            state = load_state(folder)
            if state["status"] in ACTIVE:
                state.update(status="cancelled", message="Reconstruction cancelled")
                save_state(folder, state)

    def status(self, folder: Path) -> dict:
        live = self.folder == folder and self.busy()
        state = load_state(folder)
        if not live and state["status"] in ACTIVE:
            message = f"Reconstruction stopped unexpectedly. See runs/{folder.name}/worker.log."
            state.update(status="failed", message=message, error=message)
            save_state(folder, state)
        return state


runner = Runner()


@asynccontextmanager
async def lifespan(app):
    yield
    with runner.lock:
        if runner.folder is not None:
            runner.cancel(runner.folder)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.middleware("http")
async def local_requests(request: Request, call_next):
    # Reject browser requests initiated by unrelated sites, including form posts.
    origin = request.headers.get("origin")
    if origin and origin != "http://" + request.headers.get("host", ""):
        return JSONResponse({"detail": "Use the local app to access this endpoint."}, 403)
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdecimal() or int(length) > MAX_UPLOAD + MIB:
            return JSONResponse({"detail": "Upload up to 8 GiB of photos."}, 413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC, check_dir=False), name="static")


def checked_names(images: list[UploadFile]) -> list[str]:
    if not 2 <= len(images) <= MAX_PHOTOS:
        raise HTTPException(400, f"Select between 2 and {MAX_PHOTOS} photos.")
    names = []
    for photo in images:
        name = photo.filename or ""
        if " " in name:
            raise HTTPException(400, f"COLMAP truncates {name} at the first space. "
                                     "Choose photos without spaces in their names.")
        if (not name or name.endswith(".")
                or re.search(r'[\x00-\x1f<>:"/\\|?*]', name)
                or PureWindowsPath(name).is_reserved()):
            raise HTTPException(400, f"Unsupported file name: {name!r}.")
        if Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}:
            raise HTTPException(400, f"Unsupported file format for {name}.")
        if name.casefold() in {prev.casefold() for prev in names}:
            raise HTTPException(400, f"Duplicate file name: {name}. Choose unique photo names.")
        if not photo.size or photo.size > 100 * MIB:
            raise HTTPException(413, f"{name} must be a nonempty photo of up to 100 MiB.")
        names.append(name)
    if sum(photo.size for photo in images) > MAX_UPLOAD:
        raise HTTPException(413, "Upload up to 8 GiB of photos.")
    return names


def check_disk(images: list[UploadFile], graph: str) -> None:
    """Fail before a long run instead of filling the disk halfway through matching."""
    n = len(images)
    # Revisits test up to two more pairs per photo, plus a few confirmations.
    pairs = {"sequential": 2*n, "revisits": 5*n}.get(graph, n * (n-1) // 2)
    # Originals are stored in the run and again in the ZIP. Each pair caches about
    # 13 MiB of predictions, and dense.ply takes up to 3 MiB per photo, twice.
    need = 2 * sum(photo.size for photo in images) + (14*pairs + 6*n) * MIB
    if shutil.disk_usage(ROOT).free < need:
        raise HTTPException(507, f"This run needs about {need / 1024 / MIB:.1f} GiB of free disk space. "
                                 "Free some space or select fewer photos.")


def save_photo(photo: UploadFile, path: Path) -> None:
    try:
        with Image.open(photo.file, formats=["JPEG", "PNG", "WEBP", "TIFF"]) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise HTTPException(400, f"{path.name} must be a single photo.")
            if image.width * image.height > 100_000_000 or min(image.size) < 32:
                raise HTTPException(400, f"Unsupported image size for {path.name}.")
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError, ValueError):
        raise HTTPException(400, f"Could not read {path.name}. Check that it is a valid photo.")
    photo.file.seek(0)
    with path.open("xb") as target:
        shutil.copyfileobj(photo.file, target, length=MIB)


@app.post("/api/jobs", status_code=202)
def create(images: list[UploadFile] = File(...), settings: str = Form("{}")):
    names = checked_names(images)
    try:
        options = Settings.model_validate_json(settings).model_dump()
    except ValidationError:
        raise HTTPException(400, "Invalid reconstruction settings.")
    if options["graph"] == "complete" and len(images) > MAX_COMPLETE:
        raise HTTPException(400, f"For more than {MAX_COMPLETE} photos, use Sequential or Sequential + revisits.")
    check_disk(images, options["graph"])
    with runner.lock:
        if runner.busy():
            raise HTTPException(409, "A reconstruction is already running. Wait for it to finish or cancel it.")
        folder = RUNS / uuid.uuid4().hex
        folder.mkdir(parents=True)
        try:
            dest = folder / "export" / "images"
            dest.mkdir(parents=True)
            for photo, name in zip(images, names):
                save_photo(photo, dest / name)
            (folder / "work").mkdir()
            state = dict(id=folder.name, names=names, settings=options, status="queued",
                         progress=0.0, message="Preparing reconstruction", error=None, result=None)
            save_state(folder, state)
            runner.launch(folder)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
    return state


def run_folder(job_id: str) -> Path:
    if not re.fullmatch("[0-9a-f]{32}", job_id) or not (RUNS / job_id / "status.json").is_file():
        raise HTTPException(404, "Run not found.")
    return RUNS / job_id


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    with runner.lock:
        return runner.status(run_folder(job_id))


@app.delete("/api/jobs/{job_id}")
def cancel(job_id: str):
    with runner.lock:
        folder = run_folder(job_id)
        runner.cancel(folder)
        return runner.status(folder)


@app.get("/api/jobs/{job_id}/preview/{index}")
def preview(job_id: str, index: int):
    folder = run_folder(job_id)
    path = folder / f"preview-{index}.bin"
    if load_state(folder)["status"] != "complete" or not path.is_file():
        raise HTTPException(404, "Preview not available.")
    return FileResponse(path, media_type="application/octet-stream")


@app.get("/api/jobs/{job_id}/export.zip")
def download(job_id: str):
    folder = run_folder(job_id)
    if load_state(folder)["status"] != "complete":
        raise HTTPException(409, "Export not ready.")
    return FileResponse(folder / "export.zip", media_type="application/zip", filename="export.zip")


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Local MASt3R reconstruction app")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, args=(f"http://127.0.0.1:{args.port}/",)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)

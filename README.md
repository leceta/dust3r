# MASt3R Studio

For development, start with [AGENTS.md](AGENTS.md) and the [implementation handoff](agent.md).

Double-click **Start.cmd** to start the local app and open http://127.0.0.1:7860/. Keep the console open while reconstructing. Press Ctrl+C there to stop the server. Photos stay on this computer.

## First reconstruction

1. Drop six overlapping photos of the same building corner into the sidebar. Move between shots and keep the zoom fixed. Avoid a series captured by rotating in place.
2. Keep **All pairs**, **Auto** and **Share intrinsics** for a typical single-camera set. The question marks explain each option.
3. Select **Reconstruct**. The first run may take a little longer while Windows loads the GPU libraries. You can cancel an active job. Reloading the page reconnects to the last job in this browser.
4. Drag to orbit, right-drag to pan and scroll to zoom. Press F to fit. Use the camera and grid buttons to hide overlays. If groups are disconnected, select a model in the viewer.
5. Select **Export COLMAP**. Extract the ZIP and use **File → Import model** in COLMAP, selecting `export/sparse/0`. Use `export/images` for the image path. Import additional numbered groups separately.

The viewer keeps +Z upright and limits elevation to ±85° so the orbit cannot roll or flip. Each model is levelled using EXIF orientation and straight edges across the registered photos. When vertical edges are ambiguous, the estimate falls back to average photo up. The estimate is shared by the viewer, cameras and exported point clouds. It is not a surveyed gravity measurement.

The app accepts 2–12 images for all pairs and up to 400 for sequential matching. Sequential matches each photo to the next two in list order, without loop closure. Keep long sets in walking order, because a gap in overlap splits the result into separate models. **Sequential + revisits** starts the same way, then searches the whole set for distant photos of the same place and links those whose camera position a third photo confirms. Use it when the walk turns corners or passes the same façade twice. It tests roughly twice as many pairs. It cannot connect places that no photos share. The app accepts single-frame JPEG, PNG, WebP and TIFF photos up to 100 MiB each and 8 GiB total. A sequential run temporarily caches about 26 MiB of predictions per photo (up to about 65 MiB with revisits), around 10 GiB for 400, plus two copies of the originals. Studio checks free disk space before starting. Names must be unique on Windows. The installed COLMAP 4.2.1 text reader truncates names at a space, so Studio rejects these files before processing. Original photo bytes, filenames and stored dimensions are preserved. For EXIF-rotated photos, coordinates refer to the stored raster, which may look different in viewers that auto-rotate.

## Reconstruction and export

Choose **Detail quality** before starting a reconstruction. Draft samples every 16 pixels, Standard every 8 and High every 4 for feature matching and depth optimization. High can resolve finer geometry at the cost of more processing time and memory. It does not guarantee more valid points or lower error. All modes keep the 512-pixel input and the same confidence filter. The selected quality is saved in `export.json`. To change it for a completed model, start a new reconstruction.

- MASt3R uses the official 512 metric checkpoint at full floating-point precision. Only working copies are resized and cropped. The inverse transform uses the actual rounded dimensions of each axis, crop offsets and the COLMAP pixel-center convention.
- Each pair runs symmetrically once. Reciprocal descriptor matches are filtered with a robust fundamental matrix estimate. A minimum spanning tree initializes sparse global alignment with 300 coarse and 300 fine steps. CUDA out-of-memory errors trigger CPU retry without reducing resolution. The model is released before alignment. The Windows PyTorch build may warn that expandable segments are unavailable.
- The exporter triangulates shared observations, runs Ceres bundle adjustment through PyCOLMAP and refines poses, 3D points, focal length and one radial distortion coefficient. It retains a fixed estimated principal point. Shared calibration groups use original dimensions and available camera, lens and zoom metadata. Disable sharing when zoom or camera changed and metadata is missing.
- Each numbered model contains `cameras.txt` (SIMPLE_RADIAL), `images.txt` (world-to-camera poses and full-size features) and `points3D.txt` (colored sparse points and zero-based feature tracks). Long tracks receive priority. Reprojection statistics in `export.json` are Euclidean distances across observations in original pixels. Survey accuracy requires independent measurements.
- Each connected component has a single arbitrary scale and frame. No physical scale is certified. For a single model, `dense.ply` contains each photo's MASt3R depth, placed through its refined camera and scaled to the refined tracks it observes. Photos whose depth disagrees with their tracks are left out. This cloud is approximate. When fewer than half the photos can be placed, the viewer uses adjusted sparse points. Dense points are excluded from the sparse files.
- Each run stays in `runs/<id>/`, including photos, logs, status, model and ZIP. Successful jobs discard temporary predictions. Failed or cancelled jobs may retain them. Remove unwanted run folders when the app is closed.

## Installation on another Windows x64 computer

Install Git, uv and a compatible NVIDIA driver for CUDA 12.8 if using GPU acceleration. From PowerShell in this folder run the following commands.

```powershell
.\setup.ps1
.\Start.cmd
```

Setup downloads several GB, installs the locked Python 3.11 environment, checks out the pinned upstream code and verifies the checkpoint SHA-256. No download is needed during reconstruction. For a different port, run `.venv\Scripts\python.exe server.py --port 7861`.

See the upstream [MASt3R license](https://github.com/naver/mast3r/blob/main/LICENSE) and [checkpoint conditions](https://github.com/naver/mast3r/blob/main/CHECKPOINTS_NOTICE) before use. The upstream code carries non-commercial restrictions.

## Verification

Run the unit and integration suite, then audit any unpacked Studio export with a separate text parser. Replace the example path with the folder containing export.json.

```powershell
.venv\Scripts\python.exe -m pytest -q tests
.venv\Scripts\python.exe verify_export.py .\runs\YOUR_RUN_ID\export
```

The audit checks photo dimensions, track reciprocity, point errors, positive depth and reported metrics using the text quaternions and SIMPLE_RADIAL equations. Real-image testing used photos P1180141.JPG through P1180146.JPG from Christopher Zach's [South Building dataset](https://colmap.github.io/datasets.html).

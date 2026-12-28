# MASt3R Studio implementation handoff

## What exists

This is a Windows application for reconstructing buildings from a small set of overlapping photographs. It runs a local FastAPI server and a browser UI. The intended output is a usable COLMAP text model with real multi-view tracks, plus a dense point cloud when its registration is reliable.

The original proposal used DUSt3R. The implemented backend is **MASt3R-SfM**, chosen for reciprocal descriptor matches and sparse global alignment. DUSt3R and CroCo are upstream dependencies. There is no backend selector. The work progressed from reconstruction and export to vertical alignment, orbit constraints and configurable detail quality.

The development machine has an NVIDIA RTX 1000 Ada with 6 GB VRAM. The tested environment used Python 3.11, PyTorch 2.7.1 with CUDA 12.8 and PyCOLMAP 4.2.1. Check [requirements.lock](requirements.lock) and [setup.ps1](setup.ps1) for exact versions, the upstream revision and checkpoint checksum. The official checkpoint is `MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`, stored as `mast3r.pth`. See [README.md](README.md) for installation and upstream licensing.

## Where to make changes

| Area | Entry points | Responsibilities |
|---|---|---|
| Launch and setup | [Start.cmd](Start.cmd), [setup.ps1](setup.ps1) | Open the local app, provision dependencies and verify weights |
| Job lifecycle | [server.py](server.py) | Validate uploads and settings, start one worker at a time, serve progress, cancellation, previews and ZIPs |
| Pipeline | [worker.py](worker.py) | Coordinate stages, map progress to the UI, register dense geometry, build previews and package exports |
| Reconstruction | [engine.py](engine.py) | Preprocess working copies, match pairs, split components, align cameras and extract dense points |
| Geometry | [colmap_export.py](colmap_export.py) | Group cameras, merge tracks, triangulate, refine in Ceres, write COLMAP text and read it back |
| Orientation | [vertical.py](vertical.py) | Estimate up from EXIF and image lines, then rotate the adjusted model |
| Browser | [index.html](static/index.html), [style.css](static/style.css), [app.js](static/app.js) | Photo ordering, controls, tooltips, polling, refresh recovery, model selection and download |
| Rendering | [viewer.js](static/viewer.js) | Orthographic point rendering, camera frustums, grid, axis indicator and navigation |
| Audit | [verify_export.py](verify_export.py), [tests](tests/) | Independent text reprojection and regression tests |

## Job and data flow

1. The browser sends multipart `POST /api/jobs` with repeated `images` fields in list order and a JSON string named `settings`. The server validates the files and saves unchanged originals under `runs/<id>/export/images/`. Duplicate Windows filenames and spaces are rejected. The tested COLMAP text reader truncated names at the first space.
2. The worker runs in a separate process. `GET /api/jobs/{id}` returns the persisted state. `DELETE /api/jobs/{id}` cancels the worker. The browser stores the last job ID in `localStorage` under `mast3r.job`. Refresh restores results and names. A fresh reconstruction after refresh requires reselecting files.
3. `engine.reconstruct(paths, work, settings, progress)` returns a list of components. The callback receives a fraction from 0 to 1 and a message. The worker maps reconstruction to 1–73%, export to 73–94%, then generates previews and the ZIP.
4. The geometry exporter may split a candidate component again after triangulation or outlier rejection. Use `source_component` to find the original MASt3R result. Unregistered photos remain in the archive and are listed in `export.json`.
5. The viewer fetches `GET /api/jobs/{id}/preview/{index}`. Each binary record is 16 bytes, with three little-endian float32 coordinates and four uint8 RGBA channels. Previews are capped at 500,000 points. The dense PLY uses the full accepted cloud. `GET /api/jobs/{id}/export.zip` downloads the archive.

### Component dictionary at the engine boundary

| Key | Meaning |
|---|---|
| `indices` | Zero-based indices into the original upload list, in component order |
| `c2w` | N × 4 × 4 camera-to-world transformations |
| `K` | N × 3 × 3 intrinsics in the original stored raster |
| `matches[(i, j)]` | M × 4 rows of x1, y1, x2, y2 in original pixels. The pair keys are local to the component |
| `dense_xyz`, `dense_rgb`, `dense_view` | Corresponding P × 3 positions in the initial frame, uint8 colors and sorted component-local photo indices |
| `versions` | Model and library provenance merged into export metadata |

## Reconstruction settings

| Setting | Default | Behavior |
|---|---|---|
| `graph` | `complete` | All unordered pairs for 2–12 photos. `sequential` connects the next two photos without wrapping, up to 400 inputs. Limits live in `server.py` (`MAX_PHOTOS`, `MAX_COMPLETE`, `MAX_UPLOAD`) and are mirrored at the top of `static/app.js`. `revisits` adds confirmed links between distant photos, see [revisits.py](revisits.py) |
| `device` | `auto` | CUDA when available, otherwise CPU. `cpu` forces CPU computation |
| `shared_intrinsics` | `true` | Group by stored dimensions and available camera, lens, focal length and zoom tags. Disable if metadata cannot distinguish different optics |
| `quality` | `standard` | `draft`, `standard` and `high` use grid steps of 16, 8 and 4 pixels respectively |

**Detail quality** changes the spacing of matching samples and depth anchors. Keep the same `subsample` value in `forward_mast3r`, `sparse_global_alignment` and `get_dense_pts3d`. High samples four times as many grid locations as Standard. All settings retain the same 512-pixel long edge and confidence threshold. The viewer’s point-size slider only changes rendering.

For a new setting, update `server.Settings`, the form and tooltip, the lock/restore/submit logic in `static/app.js`, the relevant processing function, tests and README. Provide defaults for older status files. The worker records settings in the export.

## Geometry decisions that matter

### Pixels and memory

- Process one unordered pair at a time in FP32. Cache symmetric results under the job's `work/` folder. SparseGA needs both directed edges for alignment. The reverse edge reuses the saved predictions.
- `revisits.py` ranks all pairs by mutual nearest whitened encoder tokens and tests two distinct places per photo. Epipolar support alone accepts repeated windows, so a link must close a triangle in relative pose with a third photo (8°, 12% of depth). A lone link between groups triggers extra neighboring pairs before it is kept or dropped. A row of identical façades can still fool this check.
- Alignment must fit long sequences in 6 GB. `_lean_alignment` releases full point maps and fallback predictions that SparseGA retains but does not read when `matching_conf_thr=0`. `_dense` replaces `get_dense_pts3d`, keeping only one point map on the device while applying the same occlusion filter. A test compares it with upstream. Alignment results vary slightly between identical GPU runs, including an arbitrary global rotation, so compare poses after removing a similarity.
- Filter reciprocal matches by descriptor confidence and MAGSAC fundamental matrix support. Unconnected groups are solved independently. After inference, release the model before alignment. CUDA out-of-memory recovery retries the affected stage on CPU after leaving the exception scope. A Windows warning about unsupported expandable segments can occur.
- Use the original stored photo axes throughout matching and export. The working image is resized to a 512-pixel long edge and center-cropped to patch multiples. For each axis, map a network pixel index back using `(index + crop_offset + 0.5) * original_size / resized_size`. The half pixel accounts for COLMAP's pixel centers. Apply the same transform to intrinsics. Use actual rounded resize dimensions on each axis.

### Poses, tracks and scale

- MASt3R alignment uses a minimum spanning tree and 300 coarse plus 300 refinement iterations. The exporter inverts camera-to-world poses for COLMAP. Camera axes are x right, y down, z forward. Text quaternions use qw, qx, qy, qz.
- Merge matching observations without assigning two different pixels from the same view to one track. Triangulate and filter before adjustment. The two Ceres passes first stabilize poses and points, then refine focal length and radial distortion with the principal point fixed. The camera model is `SIMPLE_RADIAL`.
- Prefer long tracks. When a pair already has at least 32 supporting tracks of length three or more, redundant two-view tracks must reproject within one original pixel in both views. Keep necessary two-view links. Each `POINT2D_IDX` is zero-based within its image.
- Each component has one arbitrary scale. The checkpoint name includes “metric”, but the exported model has no independent scale reference. Keep `metric=false` unless a future calibration step establishes scale.

### Vertical and dense registration

The original viewer used the mean camera direction to infer up. Portrait phone photos with EXIF orientation 6 exposed a 90° error. The current pipeline reads orientation without rotating the source files. It estimates a common vertical from undistorted line segments across registered views, falling back to average photo up when support is weak. After bundle adjustment, `level_model` applies a single rigid rotation to cameras and sparse points. Each component records `up_axis` and `vertical_estimate`.

The viewer uses the horizontal camera heading and fixes up to +Z for levelled models. Both keyboard and pointer elevation are clamped to ±85°. The grid follows the horizontal plane. Older results without `up_axis` retain the legacy camera-based view.

`dense.place` puts each photo's depth into the refined model through its adjusted camera, with a smooth depth scale from the tracks it observes. An earlier version moved the initial cloud with one similarity, which doubled façades by about a metre on a 191-photo loop because adjustment bends long paths. Photos with too few tracks or inconsistent depth are skipped. If fewer than half can be placed, the viewer uses sparse geometry. A single reliably aligned model gets `dense.ply`. Disconnected groups cannot share a meaningful dense frame. Dense points never become sparse tracks.

## Verification and diagnosis

Run the commands in [AGENTS.md](AGENTS.md) for the server and test suite. For an existing completed job, use the following read-only audit from PowerShell.

```powershell
$job = Get-ChildItem -Path .\runs -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName 'export\export.json') } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if ($job) {
    .\.venv\Scripts\python.exe verify_export.py (Join-Path $job.FullName 'export')
}
```

The exporter reopens each three-file model with PyCOLMAP. The independent audit reads the text files, checks reciprocal observations and positive depths, and recalculates per-point and overall pixel errors. For desktop acceptance, import the numbered sparse directory in COLMAP and select the original images directory. Historical testing used PyCOLMAP and independent reprojection. Desktop GUI import remains unverified.

| Symptom | First checks |
|---|---|
| No verified matches | Inspect photo overlap, order, texture and `verified_matches`. Alignment has no supported edges yet |
| OpenCV `!model.empty()` | USAC solver bug on valid matches. `epipolar_inliers` retries in shuffled order, then uses classic RANSAC. Check `worker.log` for retries |
| No stable tracks | Inspect triangulation, baseline, camera grouping and post-adjustment filtering |
| Sideways or inverted view | Check EXIF orientation, the component's `up_axis`, camera heading and both orbit input paths |
| Missing dense file | Check component count, and how many photos `dense.place` accepts, before investigating inference |
| Interrupted run | Read `status.json` and `worker.log` in the job folder. Successful jobs discard `work/`. Interrupted ones may retain predictions |

### Historical checks

These are observations from individual runs, not fixed acceptance thresholds. The original six-photo South Building test registered all six views, produced 37,565 tracks and 399,799 dense points, and measured 1.65 px mean and 0.95 px median reprojection error. Browser testing checked upload, orbit, ZIP download and byte identity of the photos. Two unrelated photo pairs produced two separate models.

The same three-photo building scene gave the following results during quality testing.

| Quality | Sparse tracks | Dense points | Mean reprojection error |
|---|---:|---:|---:|
| Draft | 659 | 273,487 | 0.59 px |
| Standard | 2,340 | 273,780 | 0.73 px |
| High | 7,789 | 274,942 | 0.89 px |

High increased sparse coverage substantially while dense point count changed little. Error statistics describe different retained observations at each setting. A lower mean alone does not establish better building geometry.

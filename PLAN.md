# MASt3R desktop workflow

1. Prepare an isolated Python environment and pin MASt3R, DUSt3R, CroCo and the official metric 512 checkpoint. Keep inference local.
2. The implementation lead coordinates two work streams. The UI provides ordered photo selection, help, progress, an interactive point viewer and download. The geometry module converts verified matches into tracks, triangulates and refines cameras, distortion and points using full sensor pixels.
3. The server stages unchanged photos per job and runs one reconstruction at a time. The engine runs one symmetric pair at a time, saves predictions to disk, rejects unsupported edges, releases weights and aligns each connected component independently.
4. Validate the text models by reading them with COLMAP bindings and independently reprojecting tracks. Check filenames, byte identity, coordinate transforms, disconnected components and the UI on a real six-photo example.

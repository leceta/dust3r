# Working on MASt3R Studio

Respond in English, even when the user writes in Spanish. Approach changes as a senior software developer.

Read [agent.md](agent.md) for the implementation history, module boundaries, geometry conventions and validation procedure. [README.md](README.md) covers setup and use. [PLAN.md](PLAN.md) records the original implementation plan. Its delegation steps describe work already completed.

## Quick start

Run these commands from the workspace root in PowerShell. Use the existing Python 3.11 virtual environment when available.

```powershell
.\.venv\Scripts\python.exe server.py --no-browser --port 7860
```

In another terminal, run the tests with the explicit test directory to avoid collecting upstream code.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```

## Preserve these project decisions

- Keep processing local. Treat `runs/` and `scratch/` as private data. Both can contain original photographs, exports and previous work. Use a fresh folder for tests.
- Keep original photo bytes, names and stored pixel dimensions intact. Maintain one consistent frame per component across the sparse model, dense cloud and viewer.
- Preserve the 512-pixel inference setting, low-memory execution and CPU fallback. The target GPU has 6 GB of VRAM.
- Keep +Z upright during orbit. Use the same vertical estimate for camera poses and geometry.
- Prefer changes in the application modules. `vendor/` is a pinned upstream checkout provisioned by `setup.ps1`. Record dependency changes in the setup files and update the documentation when behavior changes.

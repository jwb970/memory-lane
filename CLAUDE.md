# Memory Lane: notes for Claude Code

- Engine lives in `render/memorylane`. Run from `render/`: `python -m memorylane render <gpx> --preview 0.25`.
- Python must be 3.13 (bpy 5.3 wheel). `bpy` is Blender as a module: no separate Blender install.
- Use `--preview 0.12 --samples 16` while iterating on the look (~10 s); full A1 takes minutes.
- Layout measures everything as a fraction of page width (`Page.u`), so one layout serves A5 to A1.
- Route heights and stats come from the DEM, not GPS elevation (deliberate).
- Look at a preview PNG after any visual change before calling it done.
- Tests: `cd render && pytest`.

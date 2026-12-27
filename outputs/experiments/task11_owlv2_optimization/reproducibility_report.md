# SSPiano — Task 11 Reproducibility Report

- **Command**: `.\.venv\Scripts\python.exe scripts\09_owlv2_optimization.py`
- **Frozen Config**: `configs/owlv2_task11.yaml`
- **Tests**: `.\.venv\Scripts\python.exe -m pytest -v` -> **`25 passed in 24.14s`**
- **Task 09 Preservation**: All files under `outputs/experiments/task09/` remain unmodified.
- **Test Protocol**: All NMS, threshold, and prompt selections were performed strictly on `val` (`75` images); the frozen config was evaluated once on `test` (`46` valid images, `38` GT boxes).

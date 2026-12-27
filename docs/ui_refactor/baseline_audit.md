# SSPiano Studio — Phase 0 Baseline Audit

## 1. Workspace Audit

- **Root**: `d:\HocTap\HocThacSy\Môn Hệ thống thị giác máy tính_TS. Võ Thị Tường Vi\SSPiano`
- **Existing Studio Frontend / Backend**: None (`studio/`, `frontend/`, `backend/` do not exist yet).
- **Existing Python CV Research Codebase**:
  - `src/sspiano/` (data audit, color/backprojection, ORB/RANSAC matching, ResNet18, OWLv2, YOLOv8n, evaluation, visualization)
  - `scripts/01_audit_dataset.py` through `scripts/10_train_eval_yolo.py`
  - `configs/` (`dataset.yaml`, `experiment.yaml`, `owlv2_task11.yaml`, `yolo_task12.yaml`, `negative_visual_findings.json`)
  - `outputs/audit/v4/` and `outputs/experiments/task03`–`task12_yolo`
  - `tests/`: `28 passed` (`.\.venv\Scripts\python.exe -m pytest -v`)
- **Reference Template (`ai-website-cloner-template/`)**:
  - Contains Next.js `16.4.6`, React `19.3.1`, Tailwind CSS v4, shadcn `4.23.1`, Lucide icons `1.83.0`.
  - Per user instruction (*"vì mai sau tôi sẽ xóa `ai-website-cloner-template` nên hãy tạo thư mục khác chứa UI nhé"*), all new SSPiano Studio UI code will be created in a **separate standalone directory `studio/`** (Next.js frontend + FastAPI backend) without relying on `ai-website-cloner-template/` at runtime.

## 2. Environment & Dependency Audit

- **Python**: `3.12.10` in `.venv` (`torch 2.11.0+cu128`, `opencv-python 5.1.0.95`, `transformers 5.27.1`, `ultralytics 8.4.259`). Missing for Studio backend: `fastapi`, `uvicorn`, `python-multipart` (to be installed cleanly into `.venv` in Phase 1/2).
- **Node.js / npm**: `v24.19.0` / `11.17.0`.
- **GPU**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (requires serialized GPU job queue so YOLO and OWLv2 never run concurrently).

## 3. Baseline Status

- **Frontend URL / Build**: N/A (not yet scaffolded).
- **Backend URL / Health**: N/A (not yet scaffolded).
- **Pre-existing Issues**: None; all 28 Python CV tests pass and all 1,329 dataset files are intact.

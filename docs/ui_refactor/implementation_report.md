# SSPiano Studio — Implementation Report

## Architecture
- **Standalone Directory**: `studio/backend/` (FastAPI + SQLite) and `studio/frontend/` (Next.js 16 + React 19 + TypeScript strict + Tailwind v4 + `react-konva`), completely independent of `ai-website-cloner-template/`.
- **Data Integrity**: Original Dataset V4 (`piano-logo-dataset/piano-logo-dataset/`) and Tasks 03–12 outputs remain strictly read-only. Reviewer drafts, queue states, uploads (`UNASSIGNED`), and inference jobs persist in `outputs/sspiano_studio/studio.db`.
- **GPU Safety**: `StudioService` executes inference on a serialized single-worker queue and unloads prior models (`torch.cuda.empty_cache()`) between jobs to fit safely within 6GB VRAM.
- **Startup Scripts**: `start-studio.ps1` and `stop-studio.ps1` at workspace root manage backend (`127.0.0.1:8000`) and frontend (`localhost:3000`).

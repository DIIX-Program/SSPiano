"""FastAPI application for SSPiano Studio."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from studio.backend.services import StudioService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
service = StudioService(PROJECT_ROOT)

app = FastAPI(title="SSPiano Studio API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DraftBox(BaseModel):
    class_id: int = Field(..., ge=0, le=5)
    brand: str
    x_center: float = Field(..., ge=0.0, le=1.0)
    y_center: float = Field(..., ge=0.0, le=1.0)
    width: float = Field(..., gt=0.0, le=1.0)
    height: float = Field(..., gt=0.0, le=1.0)
    decision: str = Field(default="APPROVED", pattern="^(APPROVED|REJECTED|PENDING)$")


class ReviewSaveRequest(BaseModel):
    split: str
    status: str = Field(..., pattern="^(PENDING|APPROVED|REJECTED|FLAGGED)$")
    notes: str = ""
    boxes: List[DraftBox] = Field(default_factory=list)


class QueueStatusRequest(BaseModel):
    status: str = Field(..., pattern="^(OPEN|RESOLVED|DISMISSED)$")


class JobSubmitRequest(BaseModel):
    profile_id: str
    image_source: str = "dataset"
    filename: str
    split: str
    conf_threshold: Optional[float] = Field(default=None, ge=0.01, le=0.99)


class ORBInspectRequest(BaseModel):
    template_filename: str
    scene_split: str
    scene_filename: str
    nfeatures: int = Field(default=1500, ge=100, le=5000)
    ratio_threshold: float = Field(default=0.75, gt=0.1, le=1.0)
    min_matches: int = Field(default=6, ge=4, le=50)
    min_inliers: int = Field(default=5, ge=4, le=50)
    self_match_sanity: bool = False


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "sspiano-studio", "cuda": service.get_settings_info()["cuda_available"]}


@app.get("/api/overview")
def overview() -> Dict[str, Any]:
    return service.get_overview_data()


@app.get("/api/dataset")
def dataset_list(
    split: Optional[str] = None,
    brand: Optional[str] = None,
    source_type: Optional[str] = None,
    is_negative: Optional[bool] = None,
    review_status: Optional[str] = None,
    q: Optional[str] = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(24, ge=1, le=200),
) -> Dict[str, Any]:
    items = service.list_scene_images()
    if split:
        items = [i for i in items if i["split"] == split]
    if brand:
        items = [i for i in items if brand in i["brands"]]
    if source_type:
        items = [i for i in items if i["source_type"] == source_type]
    if is_negative is not None:
        items = [i for i in items if i["is_negative"] == is_negative]
    if review_status:
        items = [i for i in items if i["review_status"] == review_status]
    if q:
        ql = q.lower()
        items = [i for i in items if ql in i["filename"].lower() or any(ql in b.lower() for b in i["brands"])]

    total = len(items)
    start = (page - 1) * page_size
    return {"total": total, "page": page, "page_size": page_size, "items": items[start : start + page_size]}


@app.get("/api/templates")
def templates_list(brand: Optional[str] = None) -> Dict[str, Any]:
    items = service.list_templates()
    if brand:
        items = [i for i in items if i["brand"] == brand]
    return {"total": len(items), "items": items}


@app.get("/api/images/{split}/{filename}")
def get_scene_image(split: str, filename: str, thumb: Optional[int] = Query(default=None, ge=64, le=1024)) -> Response:
    try:
        p = service.resolve_scene_image_path(split, filename)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    data, mime = service.read_image_bytes(p, max_size=thumb)
    return Response(content=data, media_type=mime)


@app.get("/api/template-images/{filename}")
def get_template_image(filename: str, thumb: Optional[int] = Query(default=None, ge=64, le=1024)) -> Response:
    try:
        p = service.resolve_template_path(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    data, mime = service.read_image_bytes(p, max_size=thumb)
    return Response(content=data, media_type=mime)


@app.get("/api/review/{split}/{filename}")
def get_review_detail(split: str, filename: str) -> Dict[str, Any]:
    try:
        return service.get_image_detail(split, filename)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.put("/api/review/{filename}")
def save_review_draft(filename: str, req: ReviewSaveRequest) -> Dict[str, Any]:
    # Never modifies original YOLO labels or Test Ground Truth; saves versioned Studio draft in SQLite.
    saved = service.db.save_review_draft(
        filename=filename,
        split=req.split,
        status=req.status,
        notes=req.notes,
        boxes=[b.model_dump() for b in req.boxes],
    )
    return saved


@app.get("/api/queue")
def get_review_queue() -> Dict[str, Any]:
    items = service.db.list_review_queue()
    return {"total": len(items), "items": items}


@app.patch("/api/queue/{filename}")
def update_queue(filename: str, req: QueueStatusRequest) -> Dict[str, Any]:
    ok = service.db.update_queue_status(filename, req.status)
    if not ok:
        raise HTTPException(status_code=404, detail="Queue item not found")
    return {"filename": filename, "status": req.status}


@app.post("/api/uploads")
async def upload_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp"):
        raise HTTPException(status_code=400, detail="Unsupported image extension")

    raw = await file.read()
    try:
        with Image.open(Path(file.filename)) if False else __import__("io").BytesIO(raw) as bio:
            with Image.open(bio) as im:
                im.verify()
        with Image.open(__import__("io").BytesIO(raw)) as im:
            w, h = im.size
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    stored_name = f"upload_{uuid.uuid4().hex[:8]}{ext}"
    dest = service.uploads_dir / stored_name
    dest.write_bytes(raw)
    return service.db.register_upload(stored_name, file.filename, w, h, str(dest))


@app.get("/api/uploads")
def list_uploads() -> Dict[str, Any]:
    return {"items": service.db.list_uploads()}


@app.get("/api/profiles")
def list_profiles() -> Dict[str, Any]:
    return {"profiles": service.get_model_profiles()}


@app.post("/api/jobs")
def submit_job(req: JobSubmitRequest) -> Dict[str, Any]:
    return service.submit_inference_job(
        profile_id=req.profile_id,
        image_source=req.image_source,
        filename=req.filename,
        split=req.split,
        conf_threshold=req.conf_threshold,
    )


@app.get("/api/jobs")
def list_jobs() -> Dict[str, Any]:
    return {"items": service.db.list_jobs()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    job = service.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    ok = service.cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=400, detail="Job cannot be cancelled")
    return {"job_id": job_id, "status": "cancelled"}


@app.get("/api/experiments")
def get_experiments() -> Dict[str, Any]:
    return service.get_experiments_data()


@app.post("/api/orb/inspect")
def inspect_orb(req: ORBInspectRequest) -> Dict[str, Any]:
    try:
        return service.inspect_orb(
            template_filename=req.template_filename,
            scene_split=req.scene_split,
            scene_filename=req.scene_filename,
            nfeatures=req.nfeatures,
            ratio_threshold=req.ratio_threshold,
            min_matches=req.min_matches,
            min_inliers=req.min_inliers,
            self_match_sanity=req.self_match_sanity,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/export/approved")
def export_approved_yolo() -> Dict[str, Any]:
    return service.export_approved_yolo()


@app.get("/api/settings")
def get_settings() -> Dict[str, Any]:
    return service.get_settings_info()


@app.get("/api/search")
def search_all(q: str = Query("", min_length=0)) -> Dict[str, Any]:
    ql = q.strip().lower()
    images = service.list_scene_images()
    matched_imgs = [
        {"filename": i["filename"], "split": i["split"], "brands": i["brands"]}
        for i in images
        if not ql or ql in i["filename"].lower() or any(ql in b.lower() for b in i["brands"])
    ][:8]
    matched_brands = [b for b in service.brands if not ql or ql in b.lower()]
    profiles = [
        {"id": p["id"], "name": p["name"]}
        for p in service.get_model_profiles()
        if not ql or ql in p["name"].lower() or ql in p["id"].lower()
    ]
    return {"images": matched_imgs, "brands": matched_brands, "profiles": profiles}

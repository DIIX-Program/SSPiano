"""Core backend services for SSPiano Studio (read-only dataset, GPU queue, ORB debugger)."""

from __future__ import annotations

import base64
import io
import logging
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from sspiano.color.backprojection import (
    BackprojectionConfig,
    apply_backprojection,
    extract_masked_histogram,
    segment_uniform_border_foreground,
)
from sspiano.data.dataset_audit import load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.yolo_annotations import parse_yolo_label_file, yolo_to_pixel_bbox
from sspiano.matching.feature_matcher import knn_match_hamming
from sspiano.matching.homography import (
    HomographyConfig,
    LogoDetection,
    estimate_and_validate_homography,
    expand_and_clip_box,
    local_box_to_global,
    suppress_duplicate_detections,
)
from sspiano.matching.orb_detector import ORBConfig, extract_orb_features
from sspiano.matching.ratio_test import apply_lowes_ratio_test
from studio.backend.database import StudioDatabase

logger = logging.getLogger(__name__)


class StudioService:
    """Facade coordinating dataset access, experiments, ORB inspector, and serialized GPU jobs."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.dataset_cfg_path = self.project_root / "configs" / "dataset.yaml"
        self.exp_cfg_path = self.project_root / "configs" / "experiment.yaml"
        self.ds_cfg = load_dataset_config(self.dataset_cfg_path)
        with self.exp_cfg_path.open("r", encoding="utf-8") as f:
            self.exp_cfg = yaml.safe_load(f)

        self.dataset_root = (self.project_root / self.ds_cfg["dataset"]["root"]).resolve()
        self.brands_map: Dict[int, str] = {int(k): str(v) for k, v in self.ds_cfg["brands"].items()}
        self.brands: List[str] = [self.brands_map[i] for i in sorted(self.brands_map)]

        self.studio_dir = self.project_root / "outputs" / "sspiano_studio"
        self.uploads_dir = self.studio_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.db = StudioDatabase(self.studio_dir / "studio.db")

        self._job_queue: queue.Queue[Tuple[str, Dict[str, Any]]] = queue.Queue()
        self._cancelled_jobs: set[str] = set()
        self._loaded_model_key: Optional[str] = None
        self._loaded_model_obj: Any = None
        self._model_lock = threading.Lock()

        self._seed_queue_from_audits()
        self._worker = threading.Thread(target=self._gpu_worker_loop, daemon=True)
        self._worker.start()

    def _seed_queue_from_audits(self) -> None:
        """Seed initial Review Queue from real V4 adjudication & Task 11/12 findings."""
        items: List[Dict[str, str]] = [
            {
                "filename": "negative_020.jpg",
                "split": "train",
                "category": "Invalid Negative / Bad GT",
                "priority": "HIGH",
                "reason": "Nominal negative contains visible gold Bosendorfer logo (Task 02.5).",
            },
            {
                "filename": "negative_058.jpg",
                "split": "test",
                "category": "Invalid Negative / Bad GT",
                "priority": "HIGH",
                "reason": "Nominal negative contains visible gold YAMAHA logo (Task 02.5; Test GT read-only).",
            },
            {
                "filename": "negative_006.jpg",
                "split": "train",
                "category": "Uncertain",
                "priority": "MEDIUM",
                "reason": "Blurred synthesizer badge under plastic wrap (Task 02.5).",
            },
            {
                "filename": "bosendorfer15_aug.jpg",
                "split": "test",
                "category": "False Positive",
                "priority": "HIGH",
                "reason": "OWLv2 Task 09 produced false Roland plaque & nested Fazioli on 'B' glyph.",
            },
            {
                "filename": "casio11_clean.jpg",
                "split": "test",
                "category": "False Negative",
                "priority": "HIGH",
                "reason": "Tiny distant Casio logo (67x16 px) missed by ORB, OWLv2, and YOLO; Privia FP.",
            },
            {
                "filename": "roland20_clean.jpg",
                "split": "test",
                "category": "False Negative",
                "priority": "MEDIUM",
                "reason": "Tiny distant Roland logo (56x14 px) missed by classical ORB & OWLv2.",
            },
            {
                "filename": "yamaha24_clean.jpg",
                "split": "train",
                "category": "Uncertain",
                "priority": "LOW",
                "reason": "Faint/damaged logo from earlier watermark removal (annotation_report.csv).",
            },
        ]
        self.db.seed_review_queue_if_empty(items)

    # ------------------------------------------------------------------
    # Dataset & Templates (READ-ONLY)
    # ------------------------------------------------------------------
    def _load_source_type_map(self) -> Dict[str, str]:
        ann_path = self.dataset_root / self.ds_cfg["dataset"]["metadata"]["annotation_report"]
        if not ann_path.is_file():
            return {}
        df = pd.read_csv(ann_path, keep_default_na=False)
        return {str(r["filename"]).strip(): str(r["source_type"]).strip() for _, r in df.iterrows()}

    def list_scene_images(self) -> List[Dict[str, Any]]:
        """Index all scene images from canonical V4 dataset without modifying files."""
        inv_csv = self.project_root / "outputs" / "audit" / "v4" / "inventory" / "dataset_inventory.csv"
        reviews = self.db.get_all_latest_reviews()
        records: List[Dict[str, Any]] = []

        if inv_csv.is_file():
            df = pd.read_csv(inv_csv, keep_default_na=False)
            for _, r in df.iterrows():
                fn = str(r["filename"])
                cids = [int(x) for x in str(r["class_ids"]).split(";") if x != ""]
                rev = reviews.get(fn)
                records.append(
                    {
                        "filename": fn,
                        "split": str(r["split"]),
                        "source_type": str(r["source_type"]),
                        "source_group": str(r["source_group"]),
                        "is_negative": bool(r["is_negative"]),
                        "box_count": int(r["bounding_box_count"]),
                        "class_ids": cids,
                        "brands": [self.brands_map[c] for c in cids if c in self.brands_map],
                        "width": int(r["image_width"]) if str(r["image_width"]) else 0,
                        "height": int(r["image_height"]) if str(r["image_height"]) else 0,
                        "review_status": rev["status"] if rev else "UNREVIEWED",
                    }
                )
            return records

        # Fallback live scan if audit CSV missing
        stype_map = self._load_source_type_map()
        for split in ("train", "val", "test"):
            img_dir = self.dataset_root / self.ds_cfg["dataset"][f"{split}_images"]
            lbl_dir = self.dataset_root / self.ds_cfg["dataset"][f"{split}_labels"]
            for p in sorted(x for x in img_dir.iterdir() if x.is_file()):
                lbl_p = lbl_dir / f"{p.stem}.txt"
                boxes = parse_yolo_label_file(lbl_p) if lbl_p.is_file() else []
                with Image.open(p) as im:
                    w, h = im.size
                cids = sorted({b.class_id for b in boxes})
                rev = reviews.get(p.name)
                records.append(
                    {
                        "filename": p.name,
                        "split": split,
                        "source_type": stype_map.get(p.name, "unknown"),
                        "source_group": "",
                        "is_negative": len(boxes) == 0,
                        "box_count": len(boxes),
                        "class_ids": cids,
                        "brands": [self.brands_map[c] for c in cids if c in self.brands_map],
                        "width": w,
                        "height": h,
                        "review_status": rev["status"] if rev else "UNREVIEWED",
                    }
                )
        return records

    def list_templates(self) -> List[Dict[str, Any]]:
        """List all 72 reference templates from templates_report.csv."""
        rep_path = self.dataset_root / self.ds_cfg["templates"]["report"]
        df = pd.read_csv(rep_path, keep_default_na=False)
        return [
            {
                "filename": str(r["filename"]),
                "brand": str(r["brand"]),
                "class_id": int(r["class_id"]),
                "variant": str(r["variant"]),
                "source_type": str(r["source_type"]),
            }
            for _, r in df.iterrows()
        ]

    def resolve_scene_image_path(self, split: str, filename: str) -> Path:
        if split == "UNASSIGNED":
            up = self.db.get_upload(filename)
            if up and Path(up["file_path"]).is_file():
                return Path(up["file_path"])
            raise FileNotFoundError(f"Uploaded image not found: {filename}")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")
        p = (self.dataset_root / self.ds_cfg["dataset"][f"{split}_images"] / Path(filename).name).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Scene image not found: {split}/{filename}")
        return p

    def resolve_template_path(self, filename: str) -> Path:
        p = (self.dataset_root / self.ds_cfg["templates"]["images"] / Path(filename).name).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Template not found: {filename}")
        return p

    def read_image_bytes(self, image_path: Path, max_size: Optional[int] = None) -> Tuple[bytes, str]:
        """Read image bytes safely, optionally resizing to max_size thumbnail."""
        if max_size is None:
            ext = image_path.suffix.lower()
            mime = "image/png" if ext == ".png" else "image/jpeg"
            return image_path.read_bytes(), mime
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((max_size, max_size), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            return buf.getvalue(), "image/jpeg"

    def get_image_detail(self, split: str, filename: str) -> Dict[str, Any]:
        """Return GT boxes (normalized + pixel), historical predictions, and latest reviewer draft."""
        img_path = self.resolve_scene_image_path(split, filename)
        with Image.open(img_path) as im:
            w, h = im.size

        gt_boxes: List[Dict[str, Any]] = []
        if split in ("train", "val", "test"):
            lbl_path = self.dataset_root / self.ds_cfg["dataset"][f"{split}_labels"] / f"{Path(filename).stem}.txt"
            if lbl_path.is_file():
                for idx, b in enumerate(parse_yolo_label_file(lbl_path)):
                    x1, y1, x2, y2 = yolo_to_pixel_bbox(b.x_center, b.y_center, b.width, b.height, w, h)
                    gt_boxes.append(
                        {
                            "id": f"gt_{idx}",
                            "class_id": b.class_id,
                            "brand": self.brands_map.get(b.class_id, str(b.class_id)),
                            "x_center": b.x_center,
                            "y_center": b.y_center,
                            "width": b.width,
                            "height": b.height,
                            "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        }
                    )

        # Load historical predictions if filename appears in Task 12 / Task 11 / Task 09 CSVs
        predictions: List[Dict[str, Any]] = []
        pred_sources = [
            ("yolo_task12", self.project_root / "outputs" / "experiments" / "task12_yolo" / "predictions" / "test_predictions_yolo.csv"),
            ("owlv2_task11", self.project_root / "outputs" / "experiments" / "task11_owlv2_optimization" / "predictions" / "test_predictions_task11.csv"),
            ("owlv2_task09", self.project_root / "outputs" / "experiments" / "task09" / "predictions" / "test_predictions.csv"),
        ]
        for model_tag, csv_p in pred_sources:
            if not csv_p.is_file():
                continue
            df = pd.read_csv(csv_p)
            sub = df[df["filename"] == filename]
            for idx, (_, r) in enumerate(sub.iterrows()):
                coords = [float(x.strip()) for x in str(r["bbox_xyxy"]).strip("()[]").split(",")]
                predictions.append(
                    {
                        "id": f"{model_tag}_{idx}",
                        "model": model_tag,
                        "brand": str(r["brand"]),
                        "class_id": int(r["class_id"]),
                        "score": float(r["score"]),
                        "bbox_xyxy": coords,
                    }
                )

        # Also include latest completed Studio inference jobs for this image
        for job in self.db.list_jobs(limit=20):
            if job["filename"] == filename and job["status"] == "completed":
                for idx, p in enumerate(job["predictions"]):
                    predictions.append(
                        {
                            "id": f"job_{job['job_id']}_{idx}",
                            "model": job["profile_id"],
                            "brand": p["brand"],
                            "class_id": p["class_id"],
                            "score": p["score"],
                            "bbox_xyxy": p["bbox_xyxy"],
                        }
                    )

        review = self.db.get_latest_review(filename)
        return {
            "filename": filename,
            "split": split,
            "width": w,
            "height": h,
            "gt_read_only": True,
            "gt_boxes": gt_boxes,
            "predictions": predictions,
            "review_draft": review,
        }

    # ------------------------------------------------------------------
    # Overview, Experiments & System Info
    # ------------------------------------------------------------------
    def get_model_profiles(self) -> List[Dict[str, Any]]:
        """List real frozen model profiles from workspace configs."""
        yolo_cfg_p = self.project_root / "configs" / "yolo_task12.yaml"
        owl11_cfg_p = self.project_root / "configs" / "owlv2_task11.yaml"
        yolo_cfg = yaml.safe_load(yolo_cfg_p.read_text(encoding="utf-8")) if yolo_cfg_p.is_file() else {}
        owl11_cfg = yaml.safe_load(owl11_cfg_p.read_text(encoding="utf-8")) if owl11_cfg_p.is_file() else {}

        yolo_ckpt = Path(yolo_cfg.get("checkpoint_path", ""))
        return [
            {
                "id": "yolo_task12",
                "name": "YOLOv8n (Task 12 Supervised)",
                "type": "Supervised Detector",
                "checkpoint_ready": yolo_ckpt.is_file(),
                "config": yolo_cfg,
            },
            {
                "id": "owlv2_task11",
                "name": "OWLv2 (Task 11 Optimized)",
                "type": "Zero-Shot Open-Vocabulary",
                "checkpoint_ready": True,
                "config": owl11_cfg,
            },
            {
                "id": "owlv2_task09",
                "name": "OWLv2 (Task 09 Baseline)",
                "type": "Zero-Shot Open-Vocabulary",
                "checkpoint_ready": True,
                "config": {"score_threshold": 0.30, "nms_type": "baseline", "nms_iou_threshold": 0.45},
            },
            {
                "id": "orb_task05",
                "name": "ORB Full-Image (Task 05)",
                "type": "Classical Local Features",
                "checkpoint_ready": True,
                "config": self.exp_cfg.get("orb", {}),
            },
            {
                "id": "bp_orb_task06",
                "name": "Backprojection + ORB (Task 06 PROVISIONAL)",
                "type": "Classical Color + ORB",
                "checkpoint_ready": True,
                "config": self.exp_cfg.get("backprojection", {}),
            },
        ]

    def get_experiments_data(self) -> Dict[str, Any]:
        """Read actual historical experiment CSVs from outputs/experiments/."""
        task13_comp_p = self.project_root / "outputs" / "experiments" / "task13_orb_repaired" / "tables" / "four_method_comparison.csv"
        yolo_comp_p = task13_comp_p if task13_comp_p.is_file() else (self.project_root / "outputs" / "experiments" / "task12_yolo" / "tables" / "cross_method_comparison.csv")
        yolo_pb_p = self.project_root / "outputs" / "experiments" / "task12_yolo" / "tables" / "test_per_brand_yolo.csv"
        owl11_pb_p = self.project_root / "outputs" / "experiments" / "task11_owlv2_optimization" / "tables" / "test_per_brand_task11.csv"
        resnet_p = self.project_root / "outputs" / "experiments" / "task08" / "tables" / "resnet18_metrics.csv"
        color_p = self.project_root / "outputs" / "experiments" / "task03" / "tables" / "color_separation_summary.csv"
        bp_p = self.project_root / "outputs" / "experiments" / "task04" / "tables" / "hs_sv_comparison.csv"

        def read_records(p: Path) -> List[Dict[str, Any]]:
            if not p.is_file():
                return []
            return pd.read_csv(p).fillna("").to_dict(orient="records")

        return {
            "full_scene_detection": read_records(yolo_comp_p),
            "yolo_per_brand": read_records(yolo_pb_p),
            "owlv2_task11_per_brand": read_records(owl11_pb_p),
            "resnet18_classification": read_records(resnet_p),
            "color_analysis_task03": read_records(color_p),
            "backprojection_task04": read_records(bp_p),
            "sandbox_jobs": [j for j in self.db.list_jobs(limit=20) if j["status"] == "completed"],
        }

    def get_overview_data(self) -> Dict[str, Any]:
        images = self.list_scene_images()
        queue_items = self.db.list_review_queue()
        jobs = self.db.list_jobs(limit=8)
        exp = self.get_experiments_data()
        return {
            "dataset": {
                "total_images": len(images),
                "total_boxes": sum(i["box_count"] for i in images),
                "negative_images": sum(1 for i in images if i["is_negative"]),
                "splits": {
                    s: sum(1 for i in images if i["split"] == s)
                    for s in ("train", "val", "test")
                },
            },
            "queue": {
                "total": len(queue_items),
                "open": sum(1 for q in queue_items if q["status"] == "OPEN"),
                "preview": [q for q in queue_items if q["status"] == "OPEN"][:5],
            },
            "recent_jobs": jobs,
            "experiment_summary": exp["full_scene_detection"],
            "system": self.get_settings_info(),
        }

    def get_settings_info(self) -> Dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        return {
            "app_version": "1.0.0",
            "dataset_root": str(self.dataset_root),
            "runtime_storage": str(self.studio_dir),
            "database_path": str(self.db.db_path),
            "python_executable": str(Path(torch.__file__).resolve().parents[3]),
            "cuda_available": cuda_ok,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
            "torch_version": torch.__version__,
            "opencv_version": cv2.__version__,
        }

    # ------------------------------------------------------------------
    # ORB Pipeline Debugger (Task 05 / 06)
    # ------------------------------------------------------------------
    def inspect_orb(
        self,
        template_filename: str,
        scene_split: str,
        scene_filename: str,
        nfeatures: int = 1500,
        ratio_threshold: float = 0.75,
        min_matches: int = 6,
        min_inliers: int = 5,
        self_match_sanity: bool = False,
    ) -> Dict[str, Any]:
        """Run ORB -> Hamming KNN -> Ratio Test -> RANSAC Homography and return diagnostics + visual."""
        tpl_path = self.resolve_template_path(template_filename)
        bgr_ref = read_image_bgr_unicode(tpl_path)
        gray_ref = cv2.cvtColor(bgr_ref, cv2.COLOR_BGR2GRAY)

        if self_match_sanity:
            bgr_scene = bgr_ref.copy()
            gray_scene = gray_ref.copy()
        else:
            sc_path = self.resolve_scene_image_path(scene_split, scene_filename)
            bgr_scene = read_image_bgr_unicode(sc_path)
            gray_scene = cv2.cvtColor(bgr_scene, cv2.COLOR_BGR2GRAY)

        ref_cfg = ORBConfig(nfeatures=1000, edge_threshold=7, patch_size=15)
        sc_cfg = ref_cfg if self_match_sanity else ORBConfig(nfeatures=nfeatures, edge_threshold=15, patch_size=31)
        kp_ref, desc_ref, ref_ms = extract_orb_features(gray_ref, cfg=ref_cfg)
        kp_sc, desc_sc, sc_ms = extract_orb_features(gray_scene, cfg=sc_cfg)

        knn = knn_match_hamming(desc_ref, desc_sc, k=2)
        d1s = [p[0].distance for p in knn if len(p) >= 2]
        d2s = [p[1].distance for p in knn if len(p) >= 2]
        ratios = [round(d1 / d2, 4) for d1, d2 in zip(d1s, d2s) if d2 > 0]
        good = apply_lowes_ratio_test(knn, ratio_threshold=ratio_threshold)

        h_res = estimate_and_validate_homography(
            kp_ref=kp_ref,
            kp_scene=kp_sc,
            good_matches=good,
            ref_shape=gray_ref.shape,
            scene_shape=gray_scene.shape,
            cfg=HomographyConfig(min_matches=min_matches, min_inliers=min_inliers),
        )

        # Render match visualization
        vis_matches = good[:40]
        if h_res.inlier_mask is not None and any(h_res.inlier_mask):
            vis_matches = [m for m, ok in zip(good, h_res.inlier_mask) if ok][:40]
        vis = cv2.drawMatches(
            bgr_ref,
            kp_ref,
            bgr_scene,
            kp_sc,
            vis_matches,
            None,
            matchColor=(0, 220, 0) if h_res.accepted else (0, 140, 255),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        vis_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

        return {
            "template_filename": template_filename,
            "scene_filename": template_filename if self_match_sanity else scene_filename,
            "self_match_sanity": self_match_sanity,
            "ref_keypoints": len(kp_ref),
            "scene_keypoints": len(kp_sc),
            "knn_matches": len(knn),
            "good_matches": len(good),
            "mean_d1": round(float(np.mean(d1s)), 2) if d1s else None,
            "mean_d2": round(float(np.mean(d2s)), 2) if d2s else None,
            "mean_ratio": round(float(np.mean(ratios)), 4) if ratios else None,
            "ransac_inliers": h_res.inlier_count,
            "inlier_ratio": round(h_res.inlier_ratio, 4),
            "reprojection_error": round(h_res.mean_reproj_error, 3) if np.isfinite(h_res.mean_reproj_error) else None,
            "accepted": h_res.accepted,
            "rejection_reason": h_res.rejection_reason,
            "bbox_xyxy": list(h_res.bbox_xyxy) if h_res.bbox_xyxy else None,
            "runtime_ms": round(ref_ms + sc_ms, 2),
            "visualization_data_url": f"data:image/jpeg;base64,{vis_b64}" if vis_b64 else "",
        }

    # ------------------------------------------------------------------
    # Serialized GPU Inference Queue
    # ------------------------------------------------------------------
    def submit_inference_job(
        self,
        profile_id: str,
        image_source: str,
        filename: str,
        split: str,
        conf_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        cfg: Dict[str, Any] = {}
        if conf_threshold is not None:
            cfg["conf_threshold"] = conf_threshold
        job = self.db.create_job(job_id, profile_id, image_source, filename, split, cfg)
        self._job_queue.put((job_id, cfg))
        return job

    def cancel_job(self, job_id: str) -> bool:
        job = self.db.get_job(job_id)
        if not job or job["status"] not in ("queued", "running"):
            return False
        self._cancelled_jobs.add(job_id)
        if job["status"] == "queued":
            self.db.update_job(job_id, "cancelled")
        return True

    def _gpu_worker_loop(self) -> None:
        while True:
            job_id, cfg = self._job_queue.get()
            try:
                if job_id in self._cancelled_jobs:
                    self.db.update_job(job_id, "cancelled")
                    continue
                job = self.db.get_job(job_id)
                if not job:
                    continue
                self.db.update_job(job_id, "running")
                t0 = time.perf_counter()
                preds = self._execute_profile(
                    profile_id=job["profile_id"],
                    split=job["split"],
                    filename=job["filename"],
                    overrides=cfg,
                )
                runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if job_id in self._cancelled_jobs:
                    self.db.update_job(job_id, "cancelled")
                else:
                    self.db.update_job(job_id, "completed", runtime_ms=runtime_ms, predictions=preds)
            except Exception as exc:
                logger.exception("Job %s failed", job_id)
                self.db.update_job(job_id, "failed", error=str(exc))
            finally:
                self._job_queue.task_done()

    def _ensure_model(self, key: str, loader_fn):
        with self._model_lock:
            if self._loaded_model_key != key:
                self._loaded_model_obj = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._loaded_model_obj = loader_fn()
                self._loaded_model_key = key
            return self._loaded_model_obj

    def _execute_profile(
        self,
        profile_id: str,
        split: str,
        filename: str,
        overrides: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        img_path = self.resolve_scene_image_path(split, filename)

        if profile_id == "yolo_task12":
            from ultralytics import YOLO
            from sspiano.models.yolo_detector import parse_ultralytics_result

            ycfg = yaml.safe_load((self.project_root / "configs" / "yolo_task12.yaml").read_text(encoding="utf-8"))
            conf_t = float(overrides.get("conf_threshold", ycfg["conf_threshold"]))
            model = self._ensure_model("yolo_task12", lambda: YOLO(ycfg["checkpoint_path"]))
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
            res = model.predict(
                rgb,
                imgsz=int(ycfg["imgsz"]),
                conf=conf_t,
                iou=float(ycfg["iou_nms"]),
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False,
            )
            return parse_ultralytics_result(res[0] if res else None, self.brands, conf_threshold=conf_t)

        if profile_id in ("owlv2_task11", "owlv2_task09"):
            from sspiano.models.owlv2_detector import (
                DEFAULT_MODEL_ID,
                apply_nms_variant,
                load_owlv2,
                predict_owlv2_raw,
            )

            processor, model, device, _ = self._ensure_model("owlv2", lambda: load_owlv2(DEFAULT_MODEL_ID))
            if profile_id == "owlv2_task11":
                ocfg = yaml.safe_load((self.project_root / "configs" / "owlv2_task11.yaml").read_text(encoding="utf-8"))
                prompts = ocfg["prompts"]
                thresh = float(overrides.get("conf_threshold", ocfg["score_threshold"]))
                nms_type = ocfg["nms_type"]
                nms_iou = float(ocfg["nms_iou_threshold"])
                containment = float(ocfg["containment_threshold"])
            else:
                prompts = [f"{b} logo" for b in self.brands]
                thresh = float(overrides.get("conf_threshold", 0.30))
                nms_type = "baseline"
                nms_iou = 0.45
                containment = 0.70

            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
            raw_p, _ = predict_owlv2_raw(rgb, prompts, processor, model, device, min_score=thresh)
            kept, _ = apply_nms_variant(
                raw_p, self.brands, score_threshold=thresh, nms_type=nms_type, nms_iou_threshold=nms_iou, containment_threshold=containment
            )
            return kept

        if profile_id in ("orb_task05", "bp_orb_task06"):
            bgr = read_image_bgr_unicode(img_path)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            sel_tpl = pd.read_csv(self.project_root / "outputs" / "experiments" / "task03" / "templates" / "selected_templates.csv")
            sc_cfg = ORBConfig(nfeatures=2500, edge_threshold=7, patch_size=15, fast_threshold=10)
            ref_cfg = ORBConfig(nfeatures=1000, edge_threshold=5, patch_size=15, fast_threshold=10)
            h_cfg = HomographyConfig(min_matches=6, min_inliers=12, min_inlier_ratio=0.15)
            ratio_t = 0.78

            raw_dets: List[LogoDetection] = []
            kp_sc, desc_sc, _ = extract_orb_features(gray, cfg=sc_cfg)
            for _, r in sel_tpl.iterrows():
                ref_bgr = read_image_bgr_unicode(Path(str(r["crop_path"])))
                ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
                for scale in (0.20, 0.35, 0.55):
                    rs = cv2.resize(ref_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    pad = cv2.copyMakeBorder(rs, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
                    kp_ref, desc_ref, _ = extract_orb_features(pad, cfg=ref_cfg)
                    if desc_ref is None or len(kp_ref) < 6:
                        continue
                    knn = knn_match_hamming(desc_ref, desc_sc, k=2)
                    good = apply_lowes_ratio_test(knn, ratio_threshold=ratio_t)
                    h_res = estimate_and_validate_homography(kp_ref, kp_sc, good, pad.shape, gray.shape, h_cfg)
                    if h_res.accepted and h_res.bbox_xyxy is not None:
                        raw_dets.append(
                            LogoDetection(
                                brand=str(r["brand"]),
                                class_id=int(r["class_id"]),
                                template_name=f"{r['filename']}@{scale}",
                                bbox_xyxy=h_res.bbox_xyxy,
                                inliers=h_res.inlier_count,
                                inlier_ratio=h_res.inlier_ratio,
                                good_matches=len(good),
                                score=float(h_res.inlier_count) + h_res.inlier_ratio,
                            )
                        )
            kept = suppress_duplicate_detections(raw_dets, iou_threshold=0.40)
            return [
                {"brand": d.brand, "class_id": d.class_id, "bbox_xyxy": list(d.bbox_xyxy), "score": round(d.score, 4)}
                for d in kept
            ]

        raise ValueError(f"Unknown model profile: {profile_id}")

    def export_approved_yolo(self) -> Dict[str, Any]:
        """Export approved reviewer draft boxes as a clean derived YOLO training dataset."""
        import csv
        import shutil

        export_root = self.studio_dir / "exported_yolo"
        img_out = export_root / "images"
        lbl_out = export_root / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        reviews = self.db.get_all_latest_reviews()
        exported_images = 0
        approved_boxes = 0
        rejected_boxes = 0
        manifest_rows: List[Dict[str, Any]] = []

        for filename, rev in reviews.items():
            boxes = rev.get("boxes") or []
            app_boxes = [b for b in boxes if b.get("decision", "APPROVED") == "APPROVED"]
            rej_boxes = [b for b in boxes if b.get("decision") == "REJECTED"]

            if rev.get("status") != "APPROVED" and not app_boxes:
                continue

            try:
                src_img = self.resolve_scene_image_path(rev["split"], filename)
            except FileNotFoundError:
                continue

            shutil.copy2(src_img, img_out / filename)
            stem = Path(filename).stem
            lines = [
                f"{int(b['class_id'])} {float(b['x_center']):.6f} {float(b['y_center']):.6f} {float(b['width']):.6f} {float(b['height']):.6f}"
                for b in app_boxes
            ]
            (lbl_out / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

            exported_images += 1
            approved_boxes += len(app_boxes)
            rejected_boxes += len(rej_boxes)
            for b in boxes:
                manifest_rows.append(
                    {
                        "filename": filename,
                        "split": rev["split"],
                        "review_status": rev["status"],
                        "decision": b.get("decision", "APPROVED"),
                        "class_id": b["class_id"],
                        "brand": b["brand"],
                        "x_center": b["x_center"],
                        "y_center": b["y_center"],
                        "width": b["width"],
                        "height": b["height"],
                    }
                )

        manifest_path = export_root / "manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "filename",
                    "split",
                    "review_status",
                    "decision",
                    "class_id",
                    "brand",
                    "x_center",
                    "y_center",
                    "width",
                    "height",
                ],
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

        return {
            "export_dir": str(export_root),
            "exported_images": exported_images,
            "approved_boxes": approved_boxes,
            "rejected_boxes": rejected_boxes,
        }

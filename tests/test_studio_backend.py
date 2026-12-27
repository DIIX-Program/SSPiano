from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from studio.backend.app import app

client = TestClient(app)


def test_health_and_overview() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["service"] == "sspiano-studio"
    assert isinstance(data["cuda"], bool)

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    ov_data = ov.json()
    assert "dataset" in ov_data
    assert ov_data["dataset"]["total_images"] == 368
    assert ov_data["dataset"]["total_boxes"] == 319
    assert ov_data["dataset"]["splits"] == {"train": 246, "val": 75, "test": 47}


def test_dataset_and_templates_endpoints() -> None:
    ds = client.get("/api/dataset?page=1&page_size=10")
    assert ds.status_code == 200
    ds_data = ds.json()
    assert ds_data["total"] == 368
    assert len(ds_data["items"]) == 10

    first = ds_data["items"][0]
    img_res = client.get(f"/api/images/{first['split']}/{first['filename']}?thumb=160")
    assert img_res.status_code == 200
    assert img_res.headers["content-type"].startswith("image/")

    tpl = client.get("/api/templates")
    assert tpl.status_code == 200
    tpl_data = tpl.json()
    assert tpl_data["total"] == 72
    tpl_img = client.get(f"/api/template-images/{tpl_data['items'][0]['filename']}?thumb=160")
    assert tpl_img.status_code == 200


def test_upload_assigned_unassigned_split() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (128, 96), color=(30, 30, 30)).save(buf, format="PNG")
    buf.seek(0)

    up = client.post(
        "/api/uploads",
        files={"file": ("test_studio_upload.png", buf, "image/png")},
    )
    assert up.status_code == 200
    up_data = up.json()
    assert up_data["split"] == "UNASSIGNED"
    assert up_data["width"] == 128
    assert up_data["height"] == 96

    img_res = client.get(f"/api/images/UNASSIGNED/{up_data['filename']}")
    assert img_res.status_code == 200


def test_review_persistence_and_gt_readonly() -> None:
    ds = client.get("/api/dataset?split=test&page=1&page_size=1").json()
    item = ds["items"][0]
    filename = item["filename"]
    split = item["split"]

    rev = client.get(f"/api/review/{split}/{filename}")
    assert rev.status_code == 200
    rev_data = rev.json()
    assert rev_data["gt_read_only"] is True
    orig_gt = rev_data["gt_boxes"]

    payload = {
        "split": split,
        "status": "FLAGGED",
        "notes": "Test studio review draft",
        "boxes": [
            {
                "class_id": 0,
                "brand": "Yamaha",
                "x_center": 0.5,
                "y_center": 0.5,
                "width": 0.2,
                "height": 0.1,
            }
        ],
    }
    put_res = client.put(f"/api/review/{filename}", json=payload)
    assert put_res.status_code == 200
    saved = put_res.json()
    assert saved["status"] == "FLAGGED"
    assert len(saved["boxes"]) == 1

    rev_after = client.get(f"/api/review/{split}/{filename}").json()
    assert rev_after["gt_boxes"] == orig_gt
    assert rev_after["review_draft"]["status"] == "FLAGGED"

    # Test per-box APPROVED vs REJECTED and YOLO export
    mixed_payload = {
        "split": split,
        "status": "APPROVED",
        "notes": "Mixed per-box test",
        "boxes": [
            {
                "class_id": 0,
                "brand": "Yamaha",
                "x_center": 0.5,
                "y_center": 0.5,
                "width": 0.2,
                "height": 0.1,
                "decision": "APPROVED",
            },
            {
                "class_id": 4,
                "brand": "Bosendorfer",
                "x_center": 0.3,
                "y_center": 0.8,
                "width": 0.2,
                "height": 0.1,
                "decision": "REJECTED",
            },
        ],
    }
    assert client.put(f"/api/review/{filename}", json=mixed_payload).status_code == 200
    exp = client.post("/api/export/approved")
    assert exp.status_code == 200
    exp_data = exp.json()
    assert exp_data["exported_images"] >= 1
    assert exp_data["approved_boxes"] >= 1
    assert exp_data["rejected_boxes"] >= 1


def test_orb_self_match_sanity_and_search() -> None:
    tpl = client.get("/api/templates").json()["items"][0]
    res = client.post(
        "/api/orb/inspect",
        json={
            "template_filename": tpl["filename"],
            "scene_split": "train",
            "scene_filename": "unused",
            "nfeatures": 500,
            "ratio_threshold": 0.75,
            "min_matches": 8,
            "min_inliers": 6,
            "self_match_sanity": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["self_match_sanity"] is True
    assert data["ref_keypoints"] > 0
    assert data["good_matches"] > 0
    assert data["ransac_inliers"] > 0
    assert data["visualization_data_url"].startswith("data:image/jpeg;base64,")

    search = client.get("/api/search?q=Yamaha")
    assert search.status_code == 200
    sdata = search.json()
    assert len(sdata["images"]) > 0
    assert "Yamaha" in sdata["brands"]

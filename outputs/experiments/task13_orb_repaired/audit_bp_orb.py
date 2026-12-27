import ast
import sys
from pathlib import Path

sys.path.insert(0, "src")
import cv2
import pandas as pd

from sspiano.color.backprojection import BackprojectionConfig, apply_backprojection
from sspiano.color.histogram import extract_hs_histogram
from sspiano.data.logo_cropper import read_image_bgr_unicode
from sspiano.data.yolo_annotations import compute_bbox_iou

BRANDS = ["Yamaha", "Roland", "Kawai", "Casio", "Bosendorfer", "Fazioli"]
EXCL = {"negative_020.jpg", "negative_006.jpg", "negative_058.jpg"}
out_fig = Path("outputs/experiments/task13_orb_repaired/bp_fp_audit")
out_fig.mkdir(parents=True, exist_ok=True)

# Load Test GT
gt_by_img = {}
img_paths = {}
for p in sorted(Path("piano-logo-dataset/piano-logo-dataset/images/test").glob("*")):
    if p.name in EXCL:
        continue
    img_paths[p.name] = p
    bgr = read_image_bgr_unicode(p)
    h, w = bgr.shape[:2]
    lbl_p = Path("piano-logo-dataset/piano-logo-dataset/labels/test") / f"{p.stem}.txt"
    boxes = []
    if lbl_p.is_file():
        for ln in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if len(parts) == 5:
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                boxes.append((BRANDS[cid], ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)))
    gt_by_img[p.name] = boxes

# 1. Inspect the 10 BP+ORB FPs
bp_df = pd.read_csv("outputs/experiments/task13_orb_repaired/tables/test_preds_bp_orb_repaired.csv")
print("=== 10 BP+ORB FP DIAGNOSTICS ===")
for idx, r in bp_df.iterrows():
    fn = r["filename"]
    pred_box = tuple(ast.literal_eval(r["bbox_xyxy"]))
    gts = gt_by_img[fn]
    best_iou = max((compute_bbox_iou(pred_box, gb) for _, gb in gts), default=0.0)
    same_brand_iou = max((compute_bbox_iou(pred_box, gb) for b, gb in gts if b == r["brand"]), default=0.0)
    pw = pred_box[2] - pred_box[0]
    ph = pred_box[3] - pred_box[1]
    print(f"FP#{idx+1}: {fn} | pred={r['brand']} ({r['inliers']} inl) | box={pw:.1f}x{ph:.1f}px | any_gt_iou={best_iou:.3f} | same_brand_iou={same_brand_iou:.3f}")

    im = read_image_bgr_unicode(img_paths[fn])
    for gb_brand, (gx1, gy1, gx2, gy2) in gts:
        cv2.rectangle(im, (int(gx1), int(gy1)), (int(gx2), int(gy2)), (34, 197, 94), 2)
        cv2.putText(im, f"GT:{gb_brand}", (int(gx1), max(20, int(gy1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (34, 197, 94), 2)
    px1, py1, px2, py2 = [int(v) for v in pred_box]
    cv2.rectangle(im, (px1, py1), (px2, py2), (0, 0, 239), 2)
    cv2.putText(im, f"BP+ORB:{r['brand']}({r['inliers']}) IoU={same_brand_iou:.2f}", (max(5, px1), min(im.shape[0] - 8, py2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 239), 2)
    (out_fig / f"bp_fp_{idx+1:02d}_{fn}.png").write_bytes(cv2.imencode(".png", im)[1].tobytes())

# 2. Check why the 8 ORB-Full TP images failed in BP+ORB
crops_df = pd.read_csv("outputs/experiments/task03/train_crops/train_logo_crops.csv")
real_crops = crops_df[crops_df["source_type"].isin(["real_photo_cleaned", "real_photo_web"])]
bp_refs = {}
for brand in BRANDS:
    sub = real_crops[real_crops["brand"] == brand]
    acc = None
    for _, cr in sub.iterrows():
        h_mat = extract_hs_histogram(read_image_bgr_unicode(Path(str(cr["crop_path"]))), h_bins=30, s_bins=32, normalization="prob")
        acc = h_mat if acc is None else acc + h_mat
    if acc is not None:
        bp_refs[brand] = acc / float(acc.sum())

bp_cfg = BackprojectionConfig(blur_kernel=5, threshold=0.15)
orb_tp_files = [
    "bosendorfer15_aug.jpg", "bosendorfer15_clean.jpg",
    "bosendorfer21_aug.jpg", "bosendorfer21_clean.jpg",
    "bosendorfer_ai_01_grand_stage_aug.jpg", "bosendorfer_ai_03_macro_walnut.jpg",
    "bosendorfer_ai_03_macro_walnut_aug2.jpg", "casio11_aug3.jpg",
]
print("\n=== WHY 8 ORB-FULL TP IMAGES FAILED IN BP+ORB ===")
for fn in orb_tp_files:
    bgr = read_image_bgr_unicode(img_paths[fn])
    h_img, w_img = bgr.shape[:2]
    gt_brand, gt_box = gt_by_img[fn][0]
    bp_res = apply_backprojection(bgr, bp_refs[gt_brand], mode="HS", cfg=bp_cfg)
    total_rois = len(bp_res.candidate_boxes)
    best_roi_iou_all = 0.0
    best_roi_iou_top6 = 0.0
    gt_covered_all = False
    gt_covered_top6 = False
    for r_idx, (x1, y1, x2, y2) in enumerate(bp_res.candidate_boxes):
        rw, rh = x2 - x1, y2 - y1
        ex = (max(0, int(x1 - 0.25 * rw)), max(0, int(y1 - 0.25 * rh)), min(w_img, int(x2 + 0.25 * rw)), min(h_img, int(y2 + 0.25 * rh)))
        # intersection with GT / GT area
        ix1, iy1 = max(ex[0], gt_box[0]), max(ex[1], gt_box[1])
        ix2, iy2 = min(ex[2], gt_box[2]), min(ex[3], gt_box[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        gt_area = max(1.0, (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1]))
        cov = inter / gt_area
        best_roi_iou_all = max(best_roi_iou_all, cov)
        if cov >= 0.5:
            gt_covered_all = True
        if r_idx < 6:
            best_roi_iou_top6 = max(best_roi_iou_top6, cov)
            if cov >= 0.5:
                gt_covered_top6 = True
    print(f"{fn} ({gt_brand}): total_ROIs={total_rois} | GT_cov_all={best_roi_iou_all:.2f} ({gt_covered_all}) | GT_cov_top6={best_roi_iou_top6:.2f} ({gt_covered_top6})")

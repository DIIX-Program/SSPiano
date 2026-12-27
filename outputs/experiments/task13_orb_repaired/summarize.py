import ast
import sys
from pathlib import Path

sys.path.insert(0, "src")
import cv2
import pandas as pd

from sspiano.data.logo_cropper import read_image_bgr_unicode
from sspiano.evaluation.detection_metrics import evaluate_detections_one_to_one

BRANDS = ["Yamaha", "Roland", "Kawai", "Casio", "Bosendorfer", "Fazioli"]
EXCL = {"negative_020.jpg", "negative_006.jpg", "negative_058.jpg"}
tbl = Path("outputs/experiments/task13_orb_repaired/tables")
fig = Path("outputs/experiments/task13_orb_repaired/figures")
fig.mkdir(parents=True, exist_ok=True)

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
                boxes.append({"brand": BRANDS[cid], "bbox_xyxy": ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)})
    gt_by_img[p.name] = boxes

a1 = pd.read_csv(tbl / "test_preds_orb_repaired.csv")
a2 = pd.read_csv(tbl / "test_preds_bp_orb_repaired.csv")
p1, p2 = {}, {}
for _, r in a1.iterrows():
    p1.setdefault(r["filename"], []).append({"brand": r["brand"], "score": r["score"], "inliers": r["inliers"], "bbox_xyxy": ast.literal_eval(r["bbox_xyxy"])})
for _, r in a2.iterrows():
    p2.setdefault(r["filename"], []).append({"brand": r["brand"], "score": r["score"], "inliers": r["inliers"], "bbox_xyxy": ast.literal_eval(r["bbox_xyxy"])})

_, s1 = evaluate_detections_one_to_one(p1, gt_by_img, BRANDS, 0.5)
_, s2 = evaluate_detections_one_to_one(p2, gt_by_img, BRANDS, 0.5)
ys = pd.read_csv("outputs/experiments/task12_yolo/tables/cross_method_comparison.csv")

comp = pd.DataFrame([
    {"method": "ORB Full Image (Repaired, min_inliers=12)", "tp": s1["total_tp"], "fp": s1["total_fp"], "fn": s1["total_fn"], "micro_precision": s1["micro_precision"], "micro_recall": s1["micro_recall"], "micro_f1": s1["micro_f1"], "macro_f1": s1["macro_f1"]},
    {"method": "Backprojection + ORB (Repaired, min_inliers=12)", "tp": s2["total_tp"], "fp": s2["total_fp"], "fn": s2["total_fn"], "micro_precision": s2["micro_precision"], "micro_recall": s2["micro_recall"], "micro_f1": s2["micro_f1"], "macro_f1": s2["macro_f1"]},
    {"method": "OWLv2 Optimized (Task 11)", "tp": 14, "fp": 13, "fn": 24, "micro_precision": float(ys.iloc[3]["micro_precision"]), "micro_recall": float(ys.iloc[3]["micro_recall"]), "micro_f1": float(ys.iloc[3]["micro_f1"]), "macro_f1": float(ys.iloc[3]["macro_f1"])},
    {"method": "Supervised YOLOv8n (Task 12)", "tp": 23, "fp": 7, "fn": 15, "micro_precision": float(ys.iloc[4]["micro_precision"]), "micro_recall": float(ys.iloc[4]["micro_recall"]), "micro_f1": float(ys.iloc[4]["micro_f1"]), "macro_f1": float(ys.iloc[4]["macro_f1"])},
])
comp.to_csv(tbl / "four_method_comparison.csv", index=False)
print(comp.to_string(index=False))

for idx, fn in enumerate(list(p1.keys())[:9], start=1):
    im = read_image_bgr_unicode(img_paths[fn])
    for g in gt_by_img[fn]:
        x1, y1, x2, y2 = [int(v) for v in g["bbox_xyxy"]]
        cv2.rectangle(im, (x1, y1), (x2, y2), (34, 197, 94), 2)
        cv2.putText(im, f"GT:{g['brand']}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (34, 197, 94), 2)
    for pr in p1[fn]:
        x1, y1, x2, y2 = [int(v) for v in pr["bbox_xyxy"]]
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 239), 2)
        cv2.putText(im, f"ORB:{pr['brand']}({pr['inliers']})", (x1, min(im.shape[0] - 8, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 239), 2)
    ok, buf = cv2.imencode(".png", im)
    if ok:
        (fig / f"orb_gt_vs_pred_{idx:02d}_{fn}.png").write_bytes(buf.tobytes())
print("Generated", len(list(p1.keys())), "GT+Pred overlay images.")

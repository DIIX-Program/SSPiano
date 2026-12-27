Piano brand logo dataset - YOLO object detection format
========================================================
Classes: 0 Yamaha, 1 Roland, 2 Kawai, 3 Casio, 4 Bosendorfer, 5 Fazioli
Task: logo detection only (not piano classification/model recognition).
Every visible supported logo annotated with a tight box; model names,
LCD screens, keyboards and unrelated text are not annotated.
Original images unmodified; previews/ holds separate overlay copies.

Images: 350 (train 234, val 72, test 44), split grouped by source photo so augmented crops never leak
across splits.
  Yamaha: 47 images, 47 boxes
  Roland: 49 images, 49 boxes
  Kawai: 49 images, 49 boxes
  Casio: 45 images, 45 boxes
  Bosendorfer: 50 images, 56 boxes
  Fazioli: 50 images, 52 boxes
Total boxes: 298
Negative images: 60 real photos with no target
logo (Wikimedia Commons, licensed; see negatives_report.csv for
source URL/license/artist), each with an EMPTY label .txt file.
Negatives were NOT created by deleting/editing logos from
existing dataset images.
SOURCE CLASSIFICATION (AI vs real): see source_type column in
annotation_report.csv and ai_generated_report.csv. Counts: ai_generated=28, augmented_from_ai=29, augmented_from_real=117, real_photo_cleaned=116, real_photo_negative=60.
AI-generated images and crops derived from them are flagged
and must not be treated as equivalent to real photos where the
proposal requires real data; exclude source_type ai_generated /
augmented_from_ai for a real-only evaluation.
Removed 10 images containing a visible non-piano-brand
logo (store/watermark logo) - see removed_other_logo.csv.
Uncertain/tiny annotations are flagged in annotation_report.csv
note column for manual review.
Ground truth prepared for Precision/Recall/F1/IoU evaluation and
classical CV methods (Backprojection, ORB, Ratio Test, RANSAC).
No model was trained.

VERSION 3 ADDITIONS (2026-12-26)
Added 18 independent real scene images from Wikimedia Commons to meet
the per-logo independence target: 14 Casio + 4 Fazioli, each with
source/license/artist in web_additions_report.csv, annotated with
tight logo boxes, split train/val/test. Casio independent real scenes
rise from 7 to 21 and Fazioli from 16 to 20 in this dataset count
(teacher count Casio 6 + 14 = 20). Total images 368, total boxes 319,
negatives unchanged at 60 empty labels.

VERSION 4 ADDITIONS (2026-12-26)
Added templates/: 72 plain logo-only images, 12 per brand
(Yamaha, Roland, Kawai, Casio, Bosendorfer, Fazioli), rendered from
public-domain Wikimedia Commons logo files (see templates_report.csv
for source/license) in official/black/white/gold/red colour variants
on plain backgrounds at varied scale/position, each with an exact
YOLO label in templates/labels/ and a preview in templates/previews/.
These are logo templates for ORB/template-matching reference and are
NOT counted as scene images; train/val/test scene counts are
unchanged from v3 (368 images, 319 boxes, 60 empty negative labels).

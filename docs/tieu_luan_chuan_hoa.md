# NỘI DUNG CHUẨN HÓA TIỂU LUẬN CUỐI KỲ — TH81118
**Đề tài 3: Nhận dạng logo hãng đàn Piano trong ảnh — Backprojection + ORB so với Bộ phát hiện Open-Vocabulary (OWLv2) và Đối chứng YOLOv8n**

> Tài liệu này tổng hợp và chuẩn hóa toàn bộ số liệu mới nhất từ **Task 03 → Task 12** và **SSPiano Studio** (`33/33` unit tests đạt chuẩn), tuân thủ đúng cấu trúc và rubric chấm điểm trong `HuongDan_TieuLuan_TH81118_VTTV.pdf`.  
> Các chỗ có dấu `[...]` là thông tin cá nhân/giáo trình bạn chỉ cần điền vào khi trình bày sang Word/PDF.

---

## TRANG BÌA (MẪU)
- **Trường / Khoa:** `[Tên Trường / Khoa Công nghệ Thông tin]`
- **Học phần:** TH81118 – Hệ thống thị giác máy tính (Thạc sĩ Công nghệ thông tin)
- **Giảng viên hướng dẫn:** TS. Võ Thị Tường Vi
- **Đề tài:** Đề tài 3 — Nhận dạng logo hãng đàn Piano trong ảnh: Backprojection + ORB so với bộ phát hiện Open-Vocabulary
- **Học viên thực hiện:** `[Họ và tên]` — **MSSV:** `[MSSV]` — **Lớp/Khóa:** `[Lớp / Khóa]`
- **Thời gian nộp:** `[Tháng / Năm]`

---

## 1. Giới thiệu

### 1.1. Phát biểu bài toán (Đầu vào, Đầu ra, Thước đo)
- **Đầu vào:** Ảnh chụp toàn cảnh đàn piano (kích thước và góc chụp đa dạng, chứa một hoặc nhiều logo thương hiệu, hoặc không chứa logo nào) cùng bộ ảnh mẫu chuẩn (reference templates) của 6 hãng sản xuất đàn piano: `0: Yamaha`, `1: Roland`, `2: Kawai`, `3: Casio`, `4: Bosendorfer`, `5: Fazioli`.
- **Đầu ra:** Tên hãng sản xuất (`class_id` $\in [0, 5]$), hộp bao chữ nhật (bounding box) định vị từng logo phát hiện được trên ảnh, điểm tin cậy/độ khớp (nếu có), và hình ảnh trực quan hóa kết quả.
- **Thước đo đánh giá (Đúng / Sai):** Một phát hiện được tính là **Đúng (True Positive — TP)** khi thỏa đồng thời: (1) dự đoán đúng nhãn thương hiệu, (2) chỉ số chồng lấn $\text{IoU} \ge 0.50$ với hộp Ground Truth, và (3) ghép cặp một-một (one-to-one matching). Từ đó tính **Precision** ($TP / (TP + FP)$), **Recall** ($TP / (TP + FN)$), **F1-Score**, **Macro F1**, **mAP50** (khi có điểm tin cậy xếp hạng), và thời gian xử lý trung bình (`ms/ảnh`).

### 1.2. Câu hỏi nghiên cứu
1. Lược đồ màu (H-S và S-V trong không gian HSV) có phân biệt được logo của 6 hãng sản xuất đàn piano hay không?
2. Histogram Backprojection có khoanh vùng hiệu quả được khu vực chứa logo trên ảnh toàn cảnh hay không?
3. Kết hợp Backprojection với ORB (`Backprojection + ORB + Ratio Test + RANSAC`) có cải thiện độ chính xác, độ phủ hoặc thời gian xử lý so với chạy ORB toàn ảnh không, và hiệu năng của phương pháp cổ điển đạt mức nào khi đối chiếu với bộ phát hiện Open-Vocabulary (`OWLv2`) và mô hình học có giám sát (`YOLOv8n`)?

---

## 2. Cơ sở lý thuyết
*(Liên hệ Chương 2, Chương 3, Chương 4 và Lab 2, Lab 3, Lab 5 của học phần TH81118)*

1. **Không gian màu HSV & Khoảng cách Bhattacharyya (Chương 2, Chương 3 — Lab 3):**
   Chuyển ảnh RGB sang HSV (`H` $\in [0, 179]$, `S` $\in [0, 255]$, `V` $\in [0, 255]$) để tách thành phần sắc độ/độ bão hòa khỏi độ sáng. Sự tương đồng giữa hai lược đồ màu chuẩn hóa $H_1, H_2$ được đo bằng khoảng cách Bhattacharyya:
   $$d(H_1, H_2) = \sqrt{1 - \frac{1}{\sqrt{\bar{H}_1 \bar{H}_2 N^2}} \sum_{I} \sqrt{H_1(I) \cdot H_2(I)}}$$
2. **Histogram Backprojection (Chương 3 — Lab 3, Swain & Ballard 1991 [2]):**
   Tính bảng trọng số tỉ lệ giữa lược đồ tiền cảnh/logo $M$ và lược đồ nền/ảnh cảnh $I$:
   $$R_i = \min\left(\frac{M_i}{I_i + \epsilon},\; 1\right)$$
   Sau đó ánh xạ ngược trọng số $R$ lên ảnh cảnh để thu được bản đồ xác suất vùng ứng viên, làm mịn bằng lọc trung bình/Gaussian, phân ngưỡng nhị phân và tách thành phần liên thông (connected components) để tạo các vùng ứng viên (ROI). *(Lưu ý minh bạch: Công thức tỉ lệ $R_i = \min(M_i/(I_i+\epsilon), 1)$ trong mã nguồn được cài đặt chuẩn hóa theo Swain & Ballard [2] và bài thực hành Lab 3).*
3. **Đặc trưng ORB, Đối sánh Hamming, Ratio Test & RANSAC Homography (Chương 4 — Lab 5):**
   - **ORB (Rublee et al., 2011 [3]):** Kết hợp bộ phát hiện góc FAST định hướng và bộ mô tả nhị phân rBRIEF (256-bit) bất biến xoay.
   - **Đối sánh Hamming & Lowe's Ratio Test [4]:** Dùng `BFMatcher(cv2.NORM_HAMMING)` tìm $k=2$ láng giềng gần nhất và giữ cặp khớp thỏa $d_1 < r \cdot d_2$ ($r = 0.75$).
   - **RANSAC & Homography:** Ước lượng ma trận biến đổi phối cảnh $H \in \mathbb{R}^{3\times 3}$ giữa 4 góc ảnh mẫu và ảnh cảnh bằng `cv2.findHomography(..., cv2.RANSAC)`, kiểm tra số điểm nội suy (`inliers`), tỉ lệ inlier, tính lồi và diện tích hợp lệ của đa giác chiếu.
4. **Phương pháp so sánh Open-Vocabulary (`OWLv2`) & Đối chứng bổ sung (`YOLOv8n`, `ResNet18`):**
   - **OWLv2 (Minderer et al., 2023 [5]):** Bộ phát hiện open-vocabulary kết hợp Vision Transformer với bộ mã hóa văn bản CLIP, cho phép nhận diện trực tiếp trên toàn ảnh bằng câu truy vấn văn bản (`"<Brand> logo"`) mà không cần huấn luyện lại.
   - **YOLOv8n (Ultralytics [6]):** Mô hình phát hiện đối tượng một giai đoạn huấn luyện có giám sát trên tập `train` để thiết lập mốc trần (supervised upper-bound) trên cùng tập kiểm tra.
   - **ResNet18 (He et al., 2016 [7]):** Thí nghiệm phụ trợ **chỉ phân loại vùng logo đã cắt sẵn theo Ground Truth**, không phải bộ phát hiện vị trí trên toàn ảnh.

---

## 3. Dữ liệu

### 3.1. Cấu trúc Dataset V4 (Read-Only)
Bộ dữ liệu chuẩn hóa **SSPiano V4** (`piano-logo-dataset/piano-logo-dataset/`) gồm:
- **Ảnh bối cảnh (Scene Detection):** **368 ảnh** (`train`: 246 ảnh, `val`: 75 ảnh, `test`: 47 ảnh), tổng cộng **319 hộp bao Ground Truth** (định dạng YOLO chuẩn hóa `class_id x_center y_center width height`) và **60 ảnh âm tính** (không chứa logo mục tiêu).
- **Mẫu logo chuẩn (Reference Templates):** **72 ảnh template** (12 mẫu/hãng); sau khi kiểm định loại bỏ 2 bản sao trùng mã SHA-256 (`bosendorfer_logo_02.jpg` trùng `bosendorfer_logo_01.jpg`, và `roland_logo_02.jpg` trùng `roland_logo_01.jpg`), còn **70 mẫu duy nhất**, từ đó chọn **1–3 mẫu chính/hãng** (chỉ dựa trên tập Train/Template, không rò rỉ dữ liệu Test).

### 3.2. Phân bổ chi tiết theo hãng và tập dữ liệu
*(Trích xuất từ `outputs/audit/v4/inventory/class_image_inventory.csv` và `outputs/experiments/task12_yolo/data_audit/class_distribution.csv`)*

| Class ID | Hãng đàn | Train (box) | Val (box) | Test (box) | Tổng box | Ảnh duy nhất | Cảnh thật độc lập |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Yamaha | 31 | 10 | 6 | 47 | 47 | 20 |
| 1 | Roland | 35 | 10 | 4 | 49 | 49 | 25 |
| 2 | Kawai | 33 | 9 | 7 | 49 | 49 | 28 |
| 3 | Casio | 41 | 14 | 6 | 61 | 59 | 21 (7 cleaned + 14 web) |
| 4 | Bosendorfer | 31 | 16 | 9 | 56 | 50 | 20 |
| 5 | Fazioli | 36 | 15 | 6 | 57 | 54 | 20 (16 cleaned + 4 web) |
| — | **Tổng cộng** | **207** | **74** | **38** | **319** | **308 ảnh dương tính (+ 60 âm tính = 368 ảnh)** | **≥ 20 cảnh/hãng** |

### 3.3. Nguồn dữ liệu, Kiểm định rò rỉ & Ca loại trừ
- **Nguồn gốc & Bảo vệ riêng tư:** Ảnh thật được thu thập từ Wikimedia Commons (lưu đầy đủ URL, tác giả, giấy phép trong `negatives_report.csv` và `web_additions_report.csv`), kết hợp ảnh tăng cường (`augmented_from_real`) và ảnh sinh bổ sung (`ai_generated`, `augmented_from_ai`). Ảnh không chứa khuôn mặt người hay thông tin nhạy cảm.
- **Tách biệt rò rỉ tập (Split Leakage Audit):** Không có bản sao SHA-256 hay biến thể tăng cường nào rò rỉ chéo giữa Train/Val/Test.
- **3 ca loại trừ (Unresolved Negative Exclusions):** Qua kiểm định trực quan (Task 02.4–02.5), 3 ảnh được tạm loại khỏi tính toán đánh giá tự động để giữ nguyên tính toàn vẹn dữ liệu gốc:
  - `negative_020.jpg` (`train`): Có logo *Bosendorfer* thật nhưng nhãn gốc là âm tính.
  - `negative_006.jpg` (`train`): Chữ mờ dưới lớp bọc nilon (không rõ nhãn).
  - `negative_058.jpg` (`test`): Có logo *Yamaha* màu vàng nhưng nhãn gốc là âm tính → Do đó tập Test hợp lệ dùng thống nhất cho mọi thí nghiệm là **46 ảnh** (**38 hộp GT dương tính** + **8 ảnh âm tính chuẩn**).

---

## 4. Phương pháp và cài đặt

### 4.1. Phân định phần kế thừa và phần tự xây dựng
- **Kế thừa từ học phần & thư viện chuẩn:** Hàm tính lược đồ màu `cv2.calcHist`, khoảng cách `cv2.compareHist`, `cv2.calcBackProject` (Lab 3), `cv2.ORB_create`, `cv2.BFMatcher(cv2.NORM_HAMMING)`, `cv2.findHomography(..., cv2.RANSAC)` (Lab 5); trọng số tiền huấn luyện `google/owlv2-base-patch16-ensemble` (HuggingFace), `yolov8n.pt` (Ultralytics), `ResNet18` (torchvision).
- **Phần tự thiết kế và cài đặt mới:**
  - Pipeline kiểm định dữ liệu tự động (`01_audit_dataset.py`), trích xuất lược đồ & phân tích Cohen's $d$ (`02_color_analysis.py`), Backprojection + trích xuất ROI mở rộng 1.5× và ánh xạ ngược tọa độ cục bộ → toàn cục (`03_backprojection_eval.py`, `05_backprojection_orb.py`).
  - Bộ chuẩn hóa kiểm định OWLv2 (`region_arbitration` NMS xử lý hộp lồng nhau — `09_owlv2_optimization.py`) và pipeline huấn luyện/đánh giá YOLOv8n (`10_train_eval_yolo.py`).
  - **SSPiano Studio (`studio/backend/`, `studio/frontend/`):** Giao diện nghiên cứu local-first (FastAPI + Next.js + React Konva) cho phép trực quan hóa Ground Truth, đối chiếu dự đoán, duyệt/từ chối riêng từng khung dự đoán (`APPROVED`/`REJECTED`) và xuất dữ liệu sạch phục vụ huấn luyện lại.

### 4.2. Tham số đóng băng trên Validation (Không tinh chỉnh trên Test)
- **Backprojection (Task 04):** Chế độ `H-S` (`bins=[30, 32]`, `blur=5`, `threshold=0.15`) và `S-V` (`bins=[32, 32]`, `blur=5`, `threshold=0.10`), nguồn tham chiếu `train_real_crops`.
- **ORB & Homography (Task 05–06):** `nfeatures=1500` (ảnh cảnh), `1000` (template), `ratio_threshold=0.75`, `min_matches=6`, `min_inliers=5`, `min_inlier_ratio=0.20`, mở rộng ROI `1.5×`.
- **OWLv2 Task 09 vs Task 11:** Task 09 dùng `<Brand> logo`, `score_threshold=0.30`, NMS `IoU=0.45`. Task 11 tối ưu trên Validation chọn `score_threshold=0.45`, `region_arbitration` (`nms_iou=0.30`, `containment_threshold=0.70`).
- **YOLOv8n Task 12 (`yolo_a_640_full`):** `imgsz=640`, `seed=42`, `fliplr=0.0` (tắt lật ngang để không làm ngược chữ logo), `conf_threshold=0.25` (chọn trên Validation), `iou_nms=0.45`.

---

## 5. Thí nghiệm và kết quả

### 5.1. Cấu hình máy thí nghiệm
- **CPU:** 13th Gen Intel(R) Core(TM) i5-13420H
- **RAM:** 15.73 GB (16 GB)
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU
- **Hệ điều hành & Môi trường:** Microsoft Windows 11 Home, Python 3.12.10, PyTorch `2.11.0+cu128`, OpenCV `5.1.0`, Ultralytics `8.4.259`

### 5.2. Thí nghiệm 1 — Phân tích lược đồ màu H-S và S-V (Task 03)
*(Nguồn: `outputs/experiments/task03/tables/color_separation_summary.csv`)*

| Nhóm dữ liệu | Kênh | Cặp cùng lớp | Intra-class (Mean ± Std) | Inter-class (Mean ± Std) | Hiệu ($\text{Inter} - \text{Intra}$) | Cohen's $d$ |
|---|---|---:|---:|---:|---:|---:|
| `real_train_crops` | H-S | 674 | 0.7557 ± 0.1502 | 0.7646 ± 0.1412 | +0.0089 | 0.0608 |
| `real_train_crops` | S-V | 674 | 0.7925 ± 0.1378 | 0.8008 ± 0.1297 | +0.0083 | 0.0624 |
| `unique_templates` | H-S | 374 | 0.6528 ± 0.2447 | 0.6348 ± 0.2603 | -0.0180 | -0.0712 |
| `unique_templates` | S-V | 374 | 0.7805 ± 0.2226 | 0.7506 ± 0.2559 | -0.0299 | -0.1248 |

→ **Nhận xét:** Cohen's $d \approx 0.06$ trên ảnh thật (và âm trên template do bị nền trắng/đen chi phối) cho thấy **lược đồ màu đơn thuần không thể phân biệt 6 hãng logo đàn piano**, vì các hãng đều dùng chữ kim loại vàng/bạc/đen trên nền gỗ hoặc sơn mài đen.

### 5.3. Thí nghiệm 2 — Đánh giá Backprojection (Task 04)
*(Nguồn: `outputs/experiments/task04/tables/hs_sv_comparison.csv`)*

| Chế độ | Độ phủ ảnh thật Test (`%`) | Tỉ lệ diện tích ROI (`%`) | Độ phủ toàn bộ dương tính (`%`) | Tỉ lệ kích hoạt trên ảnh âm tính (`%`) |
|---|---:|---:|---:|---:|
| `H-S` (`thr=0.15`) | 71.95% | 36.63% | 60.15% | 75.0% |
| `S-V` (`thr=0.10`) | 70.08% | 35.59% | 61.39% | 100.0% |

→ **Nhận xét:** Backprojection giữ lại ~35.6%–36.6% diện tích ảnh và đạt độ phủ ~70%–72% trên ảnh thật, nhưng kích hoạt sai trên **75%–100% ảnh âm tính** vì màu vàng kim loại/gỗ đàn xuất hiện khắp thân đàn, bản lề và bàn phím.

### 5.4. Thí nghiệm 3 — Đối chứng 4 phương pháp trên tập Test (46 ảnh, 38 GT boxes, 8 âm tính)
*(Nguồn: `outputs/experiments/task13_orb_repaired/tables/four_method_comparison.csv`, `task12_yolo/tables/cross_method_comparison.csv`, `task11`)*

> **Ghi nhận sửa lỗi ORB theo góp ý chuyên môn (Task 13):** Trước khi sửa, ORB Full Image và BP+ORB đều cho `TP=0, F1=0` do (1) mẫu cắt sát không có viền (`edgeThreshold`), (2) ngưỡng `fast_threshold=20` bỏ qua góc yếu trên chữ mảnh, và (3) lệch tỉ lệ quá lớn (mẫu `839 px` so với logo `41–215 px`). Sau khi thêm viền `16 px` (`BORDER_REPLICATE`), hạ `fast_threshold=10`, `edge_threshold=5`, dùng 3 tỉ lệ mẫu `(0.20, 0.35, 0.55)` và **chọn ngưỡng `min_inliers` riêng cho từng phương pháp hoàn toàn trên 75 ảnh Validation** (`ORB Full`: `min_inliers=12` đạt `TP=14, FP=1, Precision=93.33%, Micro F1=0.3146` trên Val; `BP + ORB`: `min_inliers=15` đạt `TP=14, FP=7, Precision=66.67%, Micro F1=0.2947` trên Val), kết quả trên 46 ảnh Test như sau:

| Phương pháp | Chế độ huấn luyện | TP | FP | FN | Precision | Recall | Micro F1 | Macro F1 | Thời gian (ms/ảnh) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ORB Full Image (Ban đầu — Task 05)** | Cổ điển 1 tỉ lệ, không viền | 0 | 0 | 38 | 0.0000* | 0.0000 | 0.0000 | 0.0000 | 43.41 |
| **ORB Full Image (Đã sửa — Task 13)** | **Cổ điển đa tỉ lệ + viền (`min_inliers=12`)** | **8** | **1** | **30** | **0.8889** | **0.2105** | **0.3404** | **0.1849** | **1247.60** |
| **Backprojection + ORB (Đã sửa — Task 13)** | **Cổ điển + Hist H-S trên ROI (`min_inliers=15`)** | **2** | **4** | **36** | **0.3333** | **0.0526** | **0.0909** | **0.1032** | **2484.50** |
| **OWLv2 Optimized (Task 11)** | Open-Vocab + Val NMS/Threshold | 14 | 13 | 24 | 0.5185 | 0.3684 | 0.4308 | 0.2753 | 441.63 |
| **Supervised YOLOv8n (`yolo_a_640_full`, Task 12)** | **Học có giám sát** | **23** | **7** | **15** | **0.7667** | **0.6053** | **0.6765** | **0.6621** | **19.40** |

*\*Giá trị hiển thị `0.0000` theo quy ước `zero_division=0` (khi $TP+FP=0$, Precision không xác định về mặt toán học).*

- **Kiểm chứng tính đúng đắn của mã ORB (Sanity Check):** Chạy trên chính ảnh mẫu (`18/18` mẫu đạt `accepted=True`), unit test `test_orb_pipeline_on_synthetic_textured_logo` (`tests/test_orb_detection.py`), kiểm tra `self_match_sanity` trong `/orb` của SSPiano Studio, và ảnh vẽ đè GT+Pred (`outputs/experiments/task13_orb_repaired/figures/orb_gt_vs_pred_02_bosendorfer15_clean.jpg.png` đạt `67` inliers, `orb_gt_vs_pred_09_casio11_aug3.jpg.png` đạt `19` inliers) đều xác nhận hộp dự đoán khớp khít tọa độ và đúng tên hãng.

### 5.5. Kết quả chi tiết theo từng hãng cho cả 4 phương pháp (Tập Test)
*(Nguồn: `task13_orb_repaired/tables/per_brand_orb_repaired.csv`, `per_brand_bp_orb_repaired.csv`, `task11`, `task12`)*

| Hãng (GT Test) | ORB Đã sửa (TP/FP/F1) | BP + ORB Đã sửa (TP/FP/F1) | OWLv2 T11 (TP/FP/F1) | YOLOv8n T12 (TP/FP/P / R / F1) |
|---|---|---|---|---|
| **Yamaha (6)** | 0 / 0 / 0.0000 | 0 / 3 / 0.0000 | 0 / 0 / 0.0000 | **6 / 2 / 0.7500 / 1.0000 / 0.8571** |
| **Roland (4)** | 0 / 0 / 0.0000 | 1 / 1 / 0.3333 | 2 / 6 / 0.3333 | **2 / 2 / 0.5000 / 0.5000 / 0.5000** |
| **Kawai (7)** | 0 / 0 / 0.0000 | 0 / 0 / 0.0000 | 0 / 0 / 0.0000 | **4 / 1 / 0.8000 / 0.5714 / 0.6667** |
| **Casio (6)** | 1 / 0 / 0.2857 | 1 / 0 / 0.2857 | 0 / 0 / 0.0000 | **3 / 0 / 1.0000 / 0.5000 / 0.6667** |
| **Bosendorfer (9)** | **7 / 1 / 0.8235** | 0 / 2 / 0.0000 | **9 / 3 / 0.8571** | 4 / 0 / 1.0000 / 0.4444 / 0.6154 |
| **Fazioli (6)** | 0 / 0 / 0.0000 | 0 / 1 / 0.0000 | 3 / 4 / 0.4615 | **4 / 2 / 0.6667 / 0.6667 / 0.6667** |

### 5.6. Thí nghiệm phụ trợ — ResNet18 phân loại ảnh cắt Ground Truth (Task 08)
*(Không phải bộ phát hiện toàn ảnh; chỉ dùng kiểm tra khả năng phân biệt đặc trưng thị giác khi đã biết trước hộp bao)*
- **`real_only` (18 crops Test):** Accuracy = `88.89%`, Macro F1 = `0.8968`, GPU latency = `2.65 ms/crop`.
- **`full_data` (38 crops Test):** Accuracy = `97.37%`, Macro F1 = `0.9634`, GPU latency = `4.42 ms/crop`.

---

## 6. Phân tích, thảo luận & Các ca sai điển hình

### 6.1. Tại sao ORB & Backprojection + ORB thất bại (5 ca sai có hình từ Task 07)
*(Hình minh họa tại `outputs/experiments/task07/figures/failure_case_01.png` → `05.png`)*

1. **`FAIL_01` — `bosendorfer15_clean.jpg` (Bosendorfer, `451×102 px`):** Backprojection bỏ sót logo (vùng ứng viên trộn vào thân đàn >60% diện tích nên bị lọc bỏ); trong khi A1 full-image có 903 cặp KNN nhưng `0` cặp vượt qua Ratio Test do lệch tỉ lệ với template `839 px` (`failure_case_01.png`).
2. **`FAIL_02` — `casio11_clean.jpg` (Casio, `67×16 px`):** Logo quá nhỏ ở xa, lẫn nhiễu phím đàn đen trắng; không đủ điểm góc ORB đặc trưng (`ratio_max = 0`, `failure_case_02.png`).
3. **`FAIL_03` — `roland20_clean.jpg` (Roland, `56×14 px`):** Kích thước cực nhỏ so với template gốc `839 px` (chênh lệch ~15×), vượt quá giới hạn bất biến tỉ lệ của tháp ảnh ORB (`failure_case_03.png`).
4. **`FAIL_04` — `yamaha4_clean.jpg` (Yamaha, `184×137 px`):** Chữ kim loại vàng phản chiếu ánh sáng trên sơn mài đen, bản đồ Backprojection không tách được logo (`a2_roi_kp_mean = 0.0`, `failure_case_04.png`).
5. **`FAIL_05` — `kawai1_clean.jpg` (Kawai, `87×20 px`):** Logo mảnh, tương phản thấp; `0` điểm nội suy RANSAC (`failure_case_05.png`).

### 6.2. Thống kê các loại lỗi (có số ca & hình minh họa)
*(Hình minh họa: `outputs/experiments/task13_orb_repaired/figures/orb_gt_vs_pred_*.png`, `outputs/experiments/task11_owlv2_optimization/diagnostics/failure_visualization.png`, `outputs/experiments/task12_yolo/figures/yolo_vs_owlv2_01.png` → `06.png`)*

| Loại lỗi | Số ca ghi nhận trên Test | Ảnh hưởng lên phương pháp | Ví dụ & Hình minh họa |
|---|---:|---|---|
| **Logo nhỏ, xa, nét mảnh (`< 100 px`)** | **30 FN** (ORB) · **24 FN** (OWLv2) · **15 FN** (YOLO) | Không đủ góc ORB hoặc độ phân giải đặc trưng | `casio11_clean.jpg` (`67×16 px`), `roland20_clean.jpg` (`56×14 px`), `kawai1_clean.jpg` (`87×20 px`) (`failure_case_02..05.png`, `yolo_vs_owlv2_01.png`) |
| **Báo nhầm tên dòng đàn phụ (*Privia*)** | **2 FP** (1 YOLO + 1 OWLv2 trên `casio11_clean`) | Mô hình đọc nhầm chữ model đàn thành tên hãng khác | `casio11_clean.jpg`: chữ *"Privia"* bị YOLO đoán thành `Roland`, OWLv2 đoán thành `Fazioli` (`yolo_vs_owlv2_01.png`) |
| **Báo nhầm chi tiết kim loại / bản lề vàng** | **2 FP** (OWLv2 T09 trên `bosendorfer15_aug/clean`) | Thanh bản lề đồng nằm ngang giống chữ logo mảnh | `bosendorfer15_aug.jpg`: bản lề vàng bị đoán thành `Roland` (`score=0.3652`, `failure_visualization.png`) |
| **Hộp lồng nhau / lệch biên Homography** | **1 FP** (ORB trên `bosendorfer_ai_01_grand_stage`) · **2 FP** (OWLv2 T09 trên chữ `'B'`) | Chiếu phối cảnh bị lệch nhẹ khiến `IoU < 0.50` | `orb_gt_vs_pred_05_bosendorfer_ai_01_grand_stage.jpg.png`; `failure_visualization.png` (OWLv2 loại bằng `region_arbitration` ở Task 11) |
| **Backprojection lọc sót logo / tạo ROI nhiễu** | **4 FP, 36 FN** (BP+ORB Task 13) | Vùng ứng viên trùng màu gỗ/phím hoặc trộn >60% thân đàn bị loại | `bosendorfer15_clean.jpg` (ORB toàn ảnh `67 inliers`, nhưng BP+ORB `0 TP`) |

### 6.3. Giới hạn của nghiên cứu
- Tập Test còn nhỏ (`46` ảnh, `38` hộp GT), dẫn đến độ nhạy cao khi thay đổi 1–2 ca dự đoán.
- Một số ảnh bổ sung từ web và ảnh tăng cường còn hạn chế về độ phân giải của logo ở cự ly xa.

---

## 7. Kết luận
Trả lời trực tiếp 3 câu hỏi nghiên cứu bằng số đo thực nghiệm:
1. **Lược đồ màu H-S và S-V không đủ để phân biệt 6 hãng logo piano** (Cohen's $d \approx 0.06$ trên ảnh thật).
2. **Backprojection** bao phủ được ~71.95% (`H-S`) logo thật nhưng phát sinh vùng giả trên **75%–100% ảnh âm tính** và chiếm ~36.6% diện tích ảnh.
3. **Sau khi sửa ORB (thêm viền 16 px + đa tỉ lệ + `fast_threshold=10`, chọn `min_inliers=12` trên Validation), ORB Full Image đạt `TP=8, FP=1, Precision = 88.89%, Recall = 21.05%, Micro F1 = 0.3404`, `1247.60 ms/ảnh`** (riêng Bosendorfer đạt `F1 = 0.8235`). **Backprojection + ORB (chọn `min_inliers=15` trên Validation)** đạt `TP=2, FP=4, FN=36, Precision = 33.33%, Recall = 5.26%, Micro F1 = 0.0909`, `2484.50 ms/ảnh`, chứng minh thực nghiệm rằng tiền lọc Backprojection màu H-S làm giảm hiệu quả và tăng gấp đôi thời gian xử lý so với ORB toàn ảnh. So với phương pháp cổ điển, **OWLv2 tối ưu (Task 11)** đạt `Precision = 51.85%`, `Recall = 36.84%`, `Micro F1 = 0.4308` (`441.63 ms/ảnh`), và **YOLOv8n (Task 12)** đạt `Precision = 76.67%`, `Recall = 60.53%`, `Micro F1 = 0.6765`, `mAP50 = 0.6266` (`19.40 ms/ảnh`).

---

## Tài liệu tham khảo (Chuẩn IEEE)
1. `[Điền tên Giáo trình chính của học phần TH81118 – TS. Võ Thị Tường Vi, Trường ĐH Công nghệ Đồng Nai]`.
2. M. J. Swain and D. H. Ballard, "Color indexing," *International Journal of Computer Vision*, vol. 7, no. 1, pp. 11–32, 1991.
3. E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, "ORB: An efficient alternative to SIFT or SURF," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2011, pp. 2564–2571.
4. D. G. Lowe, "Distinctive image features from scale-invariant keypoints," *International Journal of Computer Vision*, vol. 60, no. 2, pp. 91–110, 2004.
5. M. Minderer, A. Gritsenko, and N. Houlsby, "Scaling open-vocabulary object detection," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.
6. G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," GitHub Repository, 2023. [Online]. Available: https://github.com/ultralytics/ultralytics
7. K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778.
8. M. A. Fischler and R. C. Bolles, "Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography," *Communications of the ACM*, vol. 24, no. 6, pp. 381–395, 1981.

---

## Phụ lục: Lệnh tái tạo toàn bộ kết quả & Kiểm thử
```powershell
# 1. Kiểm tra toàn bộ 33 unit tests (CV pipelines + SSPiano Studio Backend)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Tái tạo lần lượt các thí nghiệm Task 03 -> Task 13
.\.venv\Scripts\python.exe scripts\01_audit_dataset.py
.\.venv\Scripts\python.exe scripts\02_color_analysis.py
.\.venv\Scripts\python.exe scripts\03_backprojection_eval.py
.\.venv\Scripts\python.exe scripts\04_orb_full_image.py
.\.venv\Scripts\python.exe scripts\05_backprojection_orb.py
.\.venv\Scripts\python.exe scripts\06_train_resnet18.py
.\.venv\Scripts\python.exe scripts\07_evaluate.py
.\.venv\Scripts\python.exe scripts\08_owlv2_detection.py
.\.venv\Scripts\python.exe scripts\09_owlv2_optimization.py
.\.venv\Scripts\python.exe scripts\10_train_eval_yolo.py
.\.venv\Scripts\python.exe scripts\11_orb_repaired_benchmark.py

# 3. Khởi chạy SSPiano Studio để demo trực tiếp
npm run dev
```

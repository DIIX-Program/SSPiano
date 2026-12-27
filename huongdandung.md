# Hướng dẫn sử dụng SSPiano Studio

Tài liệu hướng dẫn chi tiết từng trang và từng nút bấm trong **SSPiano Studio** (bàn làm việc nghiên cứu nhận diện logo hãng đàn Piano).

---

## 1. Khởi động & Dừng hệ thống

Mở terminal tại thư mục gốc `SSPiano`:

- **Chạy hệ thống (1 lệnh duy nhất):**
  ```powershell
  npm run dev
  ```
  Lệnh này tự động bật cả **Backend FastAPI** (`http://127.0.0.1:8000`) và **Frontend Next.js** (`http://localhost:3000`).
- **Truy cập giao diện:** Mở trình duyệt vào `http://localhost:3000`.
- **Tắt hệ thống:** Nhấn `Ctrl + C` trong terminal đang chạy, hoặc chạy:
  ```powershell
  npm run stop
  ```

---

## 2. Thanh công cụ chung (Sidebar & Topbar)

Có mặt ở mọi trang:

- **Sidebar (Thanh bên trái):**
  - **Nút thu gọn/mở rộng** (góc trên phải thanh bên): Thu gọn thanh bên thành cột icon hoặc mở rộng lại.
  - **Đèn `FastAPI` (góc dưới trái):** Hiển thị `ONLINE` (chấm xanh lá) khi kết nối Backend thành công.
- **Topbar (Thanh trên cùng):**
  - **Ô tìm kiếm / `Ctrl + K` (`Cmd + K`):** Bấm vào hoặc nhấn phím tắt `Ctrl + K` để mở bảng tìm nhanh tên file ảnh, hãng đàn (`Yamaha`, `Roland`, `Kawai`, `Casio`, `Bosendorfer`, `Fazioli`), hoặc chuyển trang nhanh.
  - **Nút `VI` / `EN`:** Đổi nhanh ngôn ngữ giao diện giữa Tiếng Việt và English.
  - **Nút Mặt trời / Mặt trăng:** Đổi giao diện **Tối (Dark)** hoặc **Sáng (Light)**.

---

## 3. Hướng dẫn chi tiết từng trang

### Trang 1: Tổng quan (`/`)

![Trang Tổng quan](docs/ui_refactor/screenshots/01_overview.png)

Hiển thị bức tranh toàn cảnh của dự án:
- **4 thẻ thống kê:** Tổng ảnh bối cảnh (368), tổng khung Ground Truth (319), số mục đang chờ soát lỗi, và trạng thái GPU/CUDA.
- **Nút `Mở Soát nhãn`:** Chuyển thẳng sang trang Soát nhãn ảnh.
- **Nút `Tải ảnh & Nhận diện`:** Chuyển thẳng sang Phòng thử nghiệm để upload ảnh ngoài hoặc chạy mô hình.
- **Bảng tổng hợp nhận diện toàn ảnh:** Xem nhanh `TP / FP / FN / Precision / Recall / F1` của các phương pháp (ORB, Backprojection+ORB, OWLv2, YOLOv8n). Bấm `Xem chi tiết →` để mở trang Kết quả thực nghiệm.
- **Ưu tiên soát lỗi:** Bấm vào bất kỳ thẻ ảnh nào (ví dụ `negative_020.jpg`) để mở ngay ảnh đó trong trang Soát nhãn.

---

### Trang 2: Kho dữ liệu (`/dataset`)

![Trang Kho dữ liệu](docs/ui_refactor/screenshots/02_dataset.png)

Dùng để duyệt toàn bộ ảnh dataset, mẫu logo chuẩn và ảnh tải lên từ máy.

- **Nút `Tải ảnh từ máy` (màu cam, góc trên phải):** Chọn file ảnh `.jpg / .png / .webp` từ máy tính để đưa vào hệ thống (gán nhãn `UNASSIGNED`, không làm bẩn Dataset V4).
- **3 Tab chuyển đổi chế độ xem:**
  1. **Ảnh Dataset:** Duyệt 368 ảnh bối cảnh.
  2. **Mẫu Logo (72):** Duyệt 72 ảnh template gốc của 6 hãng đàn.
  3. **Ảnh tải lên:** Xem danh sách các ảnh bên ngoài bạn đã upload.
- **2 nút đổi kiểu hiển thị (ở tab Ảnh Dataset):** Icon **Lưới (Grid)** hoặc **Bảng (Table)**.
- **Thanh lọc:**
  - Ô tìm kiếm: Nhập tên file hoặc `source_group`.
  - Chọn tập: `train`, `val`, `test`.
  - Chọn hãng đàn: `Yamaha`, `Roland`, `Kawai`, `Casio`, `Bosendorfer`, `Fazioli`.
  - Lọc nhãn: `Có nhãn + Âm tính`, `Chỉ ảnh có logo`, `Chỉ ảnh âm tính`.
  - Lọc trạng thái duyệt: `UNREVIEWED`, `PENDING`, `APPROVED`, `FLAGGED`, `REJECTED`.
- **Mở ảnh:** Bấm vào bất kỳ thẻ ảnh nào (hoặc link `Xem chi tiết →` ở chế độ bảng) để mở sang trang **Soát nhãn ảnh**.
- **Nút `Prev` / `Next` (dưới cùng):** Chuyển trang danh sách ảnh.

---

### Trang 3: Soát nhãn ảnh (`/review`)

![Trang Soát nhãn ảnh](docs/ui_refactor/screenshots/03_review.png)

Bàn làm việc 3 cột để kiểm tra Ground Truth, dự đoán mô hình và vẽ/sửa khung nháp của người duyệt.

#### Quy ước màu khung trên ảnh:
- **Xanh lá (`#22c55e`)**: Ground Truth gốc (**chỉ đọc**, không thể sửa để bảo vệ dữ liệu chuẩn).
- **Đỏ nét đứt (`#ef4444`)**: Dự đoán lưu trữ của mô hình (**chỉ đọc**).
- **Vàng cam (`#f59e0b`)**: Khung nháp của người duyệt (**sửa được**).
- **Xanh dương (`#06b6d4`)**: Khung nháp đang được chọn.

#### Cột trái (Danh sách ảnh):
- Dropdown `ALL / train / val / test`: Lọc nhanh danh sách ảnh.
- Bấm vào tên file ảnh để nạp ảnh đó lên khung giữa.

#### Cột giữa (Khung vẽ & Thanh công cụ):
1. **Nút `Chọn / Kéo ảnh`:**
   - Kéo nền ảnh để di chuyển (Pan).
   - Bấm vào khung màu vàng cam để chọn, kéo di chuyển vị trí, hoặc kéo 8 ô vuông ở góc/cạnh để thay đổi kích thước khung.
2. **Nút `Vẽ khung nháp` (màu cam khi bật):**
   - Chọn hãng đàn ở ô dropdown ngay bên cạnh (`0: Yamaha`, `1: Roland`, `2: Kawai`, `3: Casio`, `4: Bosendorfer`, `5: Fazioli`).
   - Giữ chuột trái kéo trên ảnh để vẽ một khung logo mới.
3. **Các nút Zoom & Lịch sử (góc phải thanh công cụ):**
   - **Icon Kính lúp `+` / `-`:** Phóng to / Thu nhỏ (hoặc lăn con lăn chuột trực tiếp trên ảnh).
   - **Nút `Vừa khung`:** Thu phóng ảnh vừa khít màn hình.
   - **Nút `100%`:** Xem ảnh ở đúng kích thước pixel gốc `1:1`.
   - **Nút Quay lại (`Undo`) / Làm lại (`Redo`):** Hoàn tác hoặc khôi phục thao tác vẽ/sửa khung vừa làm.
4. **3 ô tick bên dưới ảnh:** Bật hoặc tắt hiển thị lớp `Ground Truth`, `Dự đoán mô hình`, `Nháp người duyệt`.

#### Cột phải (Bảng kiểm tra & Lưu):
- **Nút `Chép GT → Nháp`:** Sao chép toàn bộ khung Ground Truth hiện có sang làm khung nháp để bạn chỉnh sửa nhanh thay vì vẽ lại từ đầu.
- **Danh sách `Reviewer Drafts`:**
  - Bấm vào một khung để chọn.
  - Đổi tên hãng đàn ở dropdown ngay trong thẻ khung.
  - Chỉnh tay 4 số tọa độ chuẩn hóa YOLO `(x_center, y_center, width, height)` từ `0` đến `1`.
  - Bấm **icon Thùng rác màu đỏ** để xóa khung nháp đó.
- **Ô `Kết luận duyệt`:** Chọn trạng thái `PENDING`, `APPROVED`, `FLAGGED`, hoặc `REJECTED`.
- **Ô `Ghi chú`:** Nhập lý do sửa/nghi ngờ.
- **Nút `Lưu bản nháp` (màu cam):** Lưu toàn bộ khung nháp, trạng thái và ghi chú vào cơ sở dữ liệu SQLite (`outputs/sspiano_studio/studio.db`). Dữ liệu dataset gốc không bị thay đổi.

---

### Trang 4: Phòng thử nghiệm (`/detection`)

![Trang Phòng thử nghiệm](docs/ui_refactor/screenshots/04_detection.png)

Dùng để tải ảnh piano bên ngoài vào hoặc lấy ảnh Test để chạy thử các mô hình AI/CV trên GPU.

1. **Tải ảnh bên ngoài (Khung nét đứt trên cùng):**
   - Kéo thả ảnh trực tiếp vào khung, **HOẶC** bấm nút **`Chọn ảnh từ máy`** (màu cam) để chọn file ảnh từ máy tính.
   - Ảnh sau khi tải lên tự động chọn ở tab `Ảnh tải lên`.
2. **Cấu hình chạy (Cột trái):**
   - **Mô hình nhận diện:** Chọn 1 trong 5 cấu hình đóng băng (`YOLOv8n Task 12`, `OWLv2 Optimized Task 11`, `OWLv2 Baseline Task 09`, `ORB Task 05`, `Backprojection + ORB Task 06`).
   - **Thanh trượt `Ngưỡng tin cậy`:** Kéo từ `0.05` đến `0.90` để lọc bớt các khung có điểm tin cậy thấp.
   - **Nguồn ảnh đầu vào:** Chuyển giữa `Ảnh tải lên` (ảnh ngoài của bạn) và `Tập Test` (ảnh chuẩn trong dataset), rồi chọn tên file ở dropdown bên dưới.
   - **Nút `Chạy nhận diện` (màu cam):** Gửi tác vụ vào hàng đợi GPU (chạy tuần tự từng mô hình để an toàn cho VRAM 6GB).
3. **Xem kết quả (Cột phải):**
   - Ảnh xem trước sẽ vẽ trực tiếp các **khung màu đỏ** kèm tên hãng và điểm tin cậy.
   - Danh sách tọa độ chi tiết và thời gian chạy (`ms`) hiển thị ở cột bên cạnh.
   - **Nút `Hủy tác vụ`:** Hiện ra khi tác vụ đang `QUEUED` hoặc `RUNNING` để hủy giữa chừng.
   - **Nút `Mở trong Soát nhãn`:** Chuyển thẳng ảnh đang xem sang trang `/review` để phóng to/vẽ nháp.
4. **Bảng `Lịch sử hàng đợi GPU` (bên dưới):** Bấm vào bất kỳ dòng nào để xem lại ảnh và khung dự đoán của lần chạy đó.

---

### Trang 5: Kết quả thực nghiệm (`/experiments`)

![Trang Kết quả thực nghiệm](docs/ui_refactor/screenshots/05_experiments.png)

Trang chỉ đọc tổng hợp toàn bộ kết quả định lượng thật từ các file CSV của Task 03 đến Task 12:
- **So sánh Nhận diện Toàn ảnh (Tập Test):** Đối chiếu các phương pháp phát hiện vị trí logo trên toàn ảnh.
- **YOLOv8n theo từng hãng (Task 12) & OWLv2 tối ưu theo từng hãng (Task 11):** Xem Precision, Recall, F1 chi tiết cho từng thương hiệu.
- **ResNet18 Phân loại ảnh cắt logo (Task 08):** Được tách bảng riêng kèm nhãn cảnh báo `CROP CLASSIFICATION ONLY` (không phải bộ phát hiện toàn ảnh).
- **Task 03 & Task 04:** Bảng phân tích màu sắc Bhattacharyya và đánh giá Backprojection (trạng thái Tạm thời).

---

### Trang 6: Kiểm tra ORB (`/orb`)

![Trang Kiểm tra ORB](docs/ui_refactor/screenshots/06_orb.png)

Công cụ chẩn đoán lý do phương pháp cổ điển ORB khớp hoặc trượt giữa Template và ảnh bối cảnh:
1. Chọn **Mẫu logo chuẩn (Template)** trong 72 mẫu.
2. **Tùy chọn `Tự kiểm tra khớp chính nó (Template vs Template)`:** Tick vào để kiểm tra nhanh thuật toán ORB + Ratio Test + RANSAC hoạt động đúng khi cùng tỉ lệ. Bỏ tick nếu muốn chọn **Ảnh bối cảnh đích** thực tế.
3. Chỉnh thông số nếu muốn thử nghiệm: `ORB nfeatures`, `Lowe Ratio`, `Min Matches`, `Min RANSAC Inliers`.
4. Bấm nút **`Chạy kiểm tra ORB`** (màu cam).
5. Xem số điểm đặc trưng (`Ref Keypoints`, `Scene Keypoints`), số cặp qua Ratio Test, số inliers RANSAC, lý do từ chối Homography (nếu có), và ảnh nối đường khớp trực quan bên dưới.

---

### Trang 7: Hàng đợi duyệt (`/queue`)

![Trang Hàng đợi duyệt](docs/ui_refactor/screenshots/07_queue.png)

Hộp thư tập trung các ca cần người nghiên cứu kiểm tra lại (như các ảnh âm tính nghi ngờ `negative_020.jpg`, `negative_058.jpg`, `negative_006.jpg`):
- **Nút `Mở Soát nhãn`:** Mở ảnh đó ngay trong trang `/review` để kiểm tra kỹ và lưu bản nháp.
- **Nút `Đã xử lý`:** Đánh dấu mục hàng đợi chuyển sang `RESOLVED`.
- **Nút `Bỏ qua`:** Đánh dấu mục hàng đợi chuyển sang `DISMISSED`.

---

### Trang 8: Cài đặt (`/settings`)

![Trang Cài đặt](docs/ui_refactor/screenshots/08_settings.png)

- **Đổi ngôn ngữ (`Tiếng Việt (VI)` / `English (EN)`):** Bấm chọn ngôn ngữ muốn dùng, toàn bộ giao diện tự cập nhật ngay lập tức và ghi nhớ cho các lần mở sau.
- **Thông tin hệ thống & Đường dẫn:** Xem phiên bản ứng dụng, đường dẫn gốc Dataset V4 (chỉ đọc), vị trí lưu SQLite (`studio.db`), trạng thái CUDA/GPU, PyTorch và OpenCV.

# Cấu trúc thư mục dự án `SSPiano`

> Tài liệu mô tả cấu trúc cây thư mục hiện tại của dự án **SSPiano** (Dataset nhận diện logo thương hiệu đàn piano theo định dạng YOLO object detection).

```text
SSPiano/
├── tree.md                                  # Tài liệu cấu trúc thư mục dự án
└── piano-logo-dataset/
    └── piano-logo-dataset/                  # Thư mục gốc của bộ dữ liệu YOLO
        ├── README.txt                       # Mô tả bộ dữ liệu, thống kê lớp và quy tắc gán nhãn
        ├── classes.txt                      # Danh sách 6 lớp thương hiệu (theo thứ tự ID 0–5)
        ├── data.yaml                        # File cấu hình đường dẫn train/val/test và số lớp (nc: 6)
        ├── annotation_report.csv            # Báo cáo gán nhãn (gắn cờ các nhãn nhỏ/chưa chắc chắn)
        ├── removed_other_logo.csv           # Danh sách 10 ảnh đã loại bỏ do chứa logo ngoài (cửa hàng/watermark)
        ├── images/                          # Ảnh gốc đầu vào (.jpg) – tổng 290 ảnh
        │   ├── train/                       # Tập huấn luyện: 192 ảnh (.jpg)
        │   ├── val/                         # Tập kiểm định: 63 ảnh (.jpg)
        │   └── test/                        # Tập kiểm thử: 35 ảnh (.jpg)
        ├── labels/                          # Nhãn bounding box định dạng YOLO (.txt) – tổng 290 file (298 boxes)
        │   ├── train/                       # Nhãn tập train: 192 file (.txt)
        │   ├── val/                         # Nhãn tập val: 63 file (.txt)
        │   └── test/                        # Nhãn tập test: 35 file (.txt)
        └── previews/                        # Ảnh xem trước đã vẽ đè bounding box (*_preview.jpg) – 290 ảnh
```

## Thông tin tóm tắt bộ dữ liệu (`piano-logo-dataset`)

- **Số lượng lớp (`nc: 6`)**: `0: Yamaha`, `1: Roland`, `2: Kawai`, `3: Casio`, `4: Bosendorfer`, `5: Fazioli`
- **Tổng số ảnh / file nhãn**: 290 ảnh và 290 file `.txt` tương ứng (tổng 298 bounding boxes)
  - `train`: 192 ảnh / 192 nhãn
  - `val`: 63 ảnh / 63 nhãn
  - `test`: 35 ảnh / 35 nhãn
  - `previews`: 290 ảnh xem trước (`*_preview.jpg`)
- **Định dạng nhãn YOLO**: mỗi dòng trong `.txt` có dạng `<class_id> <x_center> <y_center> <width> <height>` (tọa độ chuẩn hóa).

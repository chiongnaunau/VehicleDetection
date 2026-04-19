# Vehicle Detection Project (YOLOv8)

Dự án nhận diện 8 loại phương tiện giao thông sử dụng kiến trúc YOLOv8 (Nano). Mô hình được huấn luyện để đạt hiệu năng cao trên cả ảnh và video thời gian thực, tối ưu cho các dòng GPU phổ thông như RTX 3050.

## Tính năng
- Nhận diện 8 lớp phương tiện: Ô tô, Xe máy, Xe buýt, Xe tải, Xe lam (Auto), Xe chuyên dụng (LCV), Máy kéo (Tractor), Xe nhiều trục (Multi-axle).
- Hỗ trợ đa phương thức: Chạy trực tiếp trên Webcam, file Video hoặc qua giao diện Web.
- Tối ưu hiệu năng: FPS đạt mức >300 trên GPU laptop.
- Resume Training: Hỗ trợ tiếp tục huấn luyện nếu bị ngắt quãng.

## Thông số mô hình
- Kiến trúc: YOLOv8n (Nano)
- Độ chính xác (mAP50): 81.1%
- Kích thước ảnh đầu vào: 640x640
- Máy thử nghiệm: i5-12500H | RTX 3050 4GB | 16GB RAM

## Kết quả nhận diện thực tế
Dưới đây là các kết quả nhận diện trên tập dữ liệu kiểm thử (Validation Set) để minh chứng cho độ chính xác của mô hình:

![Kết quả nhận diện 1](assets/val_result_1.jpg)
![Kết quả nhận diện 2](assets/val_result_2.jpg)
![Kết quả nhận diện 3](assets/val_result_3.jpg)

### Biểu đồ huấn luyện
![Biểu đồ huấn luyện](assets/training_curves.png)

## Cài đặt môi trường
Đảm bảo bạn đã cài đặt Python 3.10+ và các driver NVIDIA cần thiết.

```bash
# Cài đặt thư viện
pip install -r requirements.txt
```

## Cách sử dụng

### 1. Huấn luyện (Training)
```bash
# Huấn luyện mới
python train.py

# Huấn luyện tiếp từ checkpoint cũ
python train.py --resume
```

### 2. Chạy Video/Webcam
```bash
# Chạy webcam
python detect_video.py --weights weights/best.pt --source 0

# Chạy file video
python detect_video.py --weights weights/best.pt --source path/to/video.mp4
```

### 3. Giao diện Web (Streamlit)
```bash
python -m streamlit run app.py
```

## Cấu trúc dự án
- `data/`: Chứa dữ liệu ảnh và nhãn.
- `weights/`: Chứa trọng số mô hình đã huấn luyện (`best.pt`, `last.pt`).
- `assets/`: Chứa hình ảnh kết quả minh họa.
- `train.py`: Script huấn luyện mô hình.
- `detect_video.py`: Script nhận diện trên video/webcam.
- `app.py`: Ứng dụng Web AI Dashboard.
- `vehicles.yaml`: Cấu hình danh mục phương tiện.

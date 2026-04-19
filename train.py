import argparse
import os
import glob
from ultralytics import YOLO
import torch

def find_last_checkpoint():
    """Tìm kiếm file last.pt trong thư mục runs một cách thông minh"""
    possible_patterns = [
        os.path.join('runs', 'train', 'vehicle_model', 'weights', 'last.pt'),
        os.path.join('runs', 'detect', 'runs', 'train', 'vehicle_model', 'weights', 'last.pt'),
        'runs/**/last.pt'
    ]
    
    for pattern in possible_patterns:
        files = glob.glob(pattern, recursive=True)
        if files:
            # Trả về file có thời gian sửa đổi mới nhất
            return max(files, key=os.path.getmtime)
    return None

def train_model(resume=False):
    # Kiểm tra GPU
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"Đang sử dụng thiết bị: {device}")

    # Tìm file checkpoint
    last_weights = find_last_checkpoint()

    if resume and last_weights and os.path.exists(last_weights):
        print(f"Phát hiện checkpoint cũ tại: {last_weights}")
        # Thay vì resume=True (gây lỗi khi chuyển CPU -> GPU), 
        # chúng ta load weights cũ và bắt đầu session mới
        model = YOLO(last_weights)
        print("Đang bắt đầu session huấn luyện mới trên GPU từ thành quả đã học được...")
        
        model.train(
            data='vehicles.yaml',
            epochs=50,
            imgsz=640,
            batch=16,
            device=device,
            project='runs/train',
            name='vehicle_model_v2', # Tạo folder mới để tránh xung đột
            save=True,
            exist_ok=True,
            workers=0                # Sửa lỗi WinError 1455 trên Windows
        )
    else:
        if resume:
            print(f"Cảnh báo: Không tìm thấy file checkpoint để resume. Sẽ bắt đầu huấn luyện mới.")
        
        # Khởi tạo mô hình YOLOv8 Nano mới
        model = YOLO('yolov8n.pt')

        # Bắt đầu huấn luyện mới
        model.train(
            data='vehicles.yaml',    # File cấu hình dữ liệu
            epochs=50,               # Số vòng huấn luyện
            imgsz=640,               # Kích thước ảnh
            batch=16,                # Batch size
            device=device,           # Sử dụng GPU 
            project='runs/train',    # Thư mục lưu kết quả
            name='vehicle_model',    # Tên phiên bản huấn luyện
            save=True,
            exist_ok=True,           # Cho phép ghi đè/dùng lại thư mục nếu đã tồn tại
            workers=0                # Sửa lỗi WinError 1455 trên Windows
        )

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true', help='Tiếp tục huấn luyện từ checkpoint cuối cùng')
    args = parser.parse_args()
    
    train_model(resume=args.resume)

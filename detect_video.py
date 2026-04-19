import cv2
from ultralytics import YOLO
import argparse
import os

def run_detection(weights='yolov8n.pt', source='0'):
    """
    Chạy nhận diện đối tượng trên Video hoặc Webcam.
    weights: Đường dẫn đến file .pt (mặc định là yolov8n.pt)
    source: '0' cho webcam hoặc đường dẫn đến file video
    """
    # Load mô hình
    if not os.path.exists(weights) and weights != 'yolov8n.pt':
        print(f"Cảnh báo: Không tìm thấy {weights}, sử dụng mô hình mặc định.")
        model = YOLO('yolov8n.pt')
    else:
        model = YOLO(weights)

    # Xử lý nguồn vào
    is_webcam = source == '0'
    cap = cv2.VideoCapture(0 if is_webcam else source)

    if not cap.isOpened():
        print("Lỗi: Không thể mở nguồn video.")
        return

    print("Nhấn 'q' để thoát.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Chạy inference
        # stream=True giúp tiết kiệm bộ nhớ khi chạy video dài
        results = model(frame, stream=True)

        for r in results:
            annotated_frame = r.plot()  # Vẽ bounding boxes và labels lên frame

            # Hiển thị kết quả
            cv2.imshow("YOLOv8 Vehicle Detection", annotated_frame)

        # Thoát khi nhấn phím 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='Đường dẫn đến file weights (.pt)')
    parser.add_argument('--source', type=str, default='0', help='Nguồn: 0 (webcam) hoặc đường dẫn video')
    args = parser.parse_args()

    run_detection(args.weights, args.source)

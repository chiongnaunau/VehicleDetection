import streamlit as st
import cv2
import PIL.Image
import numpy as np
from ultralytics import YOLO
import os
import tempfile
import plotly.express as px
import pandas as pd

# === Cấu hình trang ===
st.set_page_config(
    page_title="AI Vehicle Detection Dashboard",
    page_icon="🚗",
    layout="wide",
)

# === Custom CSS cho giao diện Premium ===
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;700&display=swap');
    
    .stApp {
        background-color: #0b0e14;
        color: #ffffff;
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header styling */
    h1, h2, h3 {
        color: #00d4ff !important;
        background: -webkit-linear-gradient(#00d4ff, #0088ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #11151c;
        border-right: 1px solid #1e2530;
    }
    
    /* Card styling */
    .stUploadedFile {
        background-color: #161b22;
        border: 2px dashed #00d4ff;
        border-radius: 15px;
    }
    
    /* Button transition */
    .stButton>button {
        background: linear-gradient(45deg, #00d4ff, #0088ff);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 700;
        transition: 0.3s all ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0, 212, 255, 0.4);
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: #161b22;
        border-radius: 10px 10px 0 0;
        color: #888;
        padding: 0 30px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #1e2530;
        color: #00d4ff !important;
        border-bottom: 2px solid #00d4ff !important;
    }
</style>
""", unsafe_allow_html=True)

# === Load Model ===
@st.cache_resource
def load_model():
    model_path = "weights/best.pt"
    if not os.path.exists(model_path):
        # Fallback if best.pt is not found yet
        return YOLO("yolov8n.pt")
    return YOLO(model_path)

model = load_model()

# === Sidebar ===
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2555/2555013.png", width=100)
    st.title("AI Settings")
    
    confidence = st.slider("Độ tự tin (Confidence)", 0.0, 1.0, 0.4, 0.05)
    iou = st.slider("Độ giao thoa (IoU)", 0.0, 1.0, 0.45, 0.05)
    
    st.markdown("---")
    st.subheader("Về Dự Án")
    st.write("Hệ thống nhận diện giao thông thông minh sử dụng YOLOv8 Nano. Tối ưu hóa cho các thiết bị GPU Laptop.")
    st.info("Mô hình hiện tại: **Vehicle-v8n-8classes**")
    st.success("Trạng thái GPU: **Active (RTX 3050)**")

# === Main Page ===
st.title("🚀 AI Vehicle Detection Dashboard")
st.write("Giải pháp theo dõi giao thông thông minh ứng dụng Machine Learning.")

tab1, tab2 = st.tabs(["🖼 Nhận diện Ảnh", "🎥 Nhận diện Video"])

# --- Tab 1: Image Detection ---
with tab1:
    uploaded_file = st.file_uploader("Tải ảnh phương tiện (JPG, PNG, JPEG)", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = PIL.Image.open(uploaded_file)
        img_array = np.array(image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📸 Bản gốc")
            st.image(image, use_column_width=True)
            
        with col2:
            st.subheader("🧠 Kết quả AI")
            # Run inference
            results = model.predict(source=img_array, conf=confidence, iou=iou)
            
            # Plot results
            res_plotted = results[0].plot()
            st.image(res_plotted, channels="RGB" if len(img_array.shape)==2 else "BGR", use_column_width=True)
            
        # Thống kê bằng biểu đồ
        st.markdown("---")
        st.subheader("📊 Phân tích dữ liệu")
        
        class_ids = results[0].boxes.cls.int().tolist()
        class_names = results[0].names
        
        if class_ids:
            counts = pd.Series(class_ids).value_counts().reset_index()
            counts.columns = ['id', 'count']
            counts['Class'] = counts['id'].map(class_names)
            
            c1, c2 = st.columns([2, 1])
            with c1:
                fig = px.bar(counts, x='Class', y='count', 
                             title='Số lượng từng loại phương tiện',
                             color='count', color_continuous_scale='Tealgrn')
                fig.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
            
            with c2:
                st.write("**Bảng thống kê:**")
                st.dataframe(counts[['Class', 'count']], hide_index=True, use_container_width=True)
        else:
            st.warning("Không tìm thấy phương tiện nào trong ảnh này.")

# --- Tab 2: Video Detection ---
with tab2:
    video_file = st.file_uploader("Tải video giao thông (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])
    
    if video_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())
        
        col_vid1, col_vid2 = st.columns([3, 1])
        
        with col_vid1:
            st_frame = st.empty()
            st.info("Đang xử lý luồng video qua GPU...")
        
        with col_vid2:
            st.subheader("Tracking")
            stats_box = st.empty()
            stop_button = st.button("⏹ Dừng Video")
        
        cap = cv2.VideoCapture(tfile.name)
        
        while cap.isOpened() and not stop_button:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Run inference
            results = model.predict(frame, conf=confidence, iou=iou, stream=True)
            
            for r in results:
                res_plotted = r.plot()
                st_frame.image(res_plotted, channels="BGR", use_column_width=True)
                
                # Update stats live
                c_ids = r.boxes.cls.int().tolist()
                if c_ids:
                    live_counts = pd.Series(c_ids).value_counts()
                    count_str = "\n".join([f"- **{model.names[i]}**: {c}" for i, c in live_counts.items()])
                    stats_box.markdown(f"**Trong khung hình:**\n{count_str}")
                else:
                    stats_box.write("Đang chờ đối tượng...")
            
        cap.release()
        st.success("Đã hoàn tất xử lý video.")

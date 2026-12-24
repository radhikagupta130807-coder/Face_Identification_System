import streamlit as st
import cv2
import numpy as np
import pickle
import pandas as pd
from datetime import datetime
import os
from PIL import Image

st.set_page_config(page_title="AI Face Recognition & Attendance", page_icon="🛡️", layout="wide")

st.title("🛡️ AI Face Identification & Smart Attendance System")
st.markdown("Real-time CNN Face Detection (**YuNet**) & 128-D Feature Recognition (**SFace**)")

@st.cache_resource
def load_models():
    detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320))
    recognizer = cv2.FaceRecognizerSF.create("face_recognition_sface_2021dec.onnx", "")
    return detector, recognizer

detector, recognizer = load_models()

if os.path.exists("face_embeddings.pkl"):
    with open("face_embeddings.pkl", "rb") as f:
        raw_data = pickle.load(f)
else:
    st.error("⚠️ 'face_embeddings.pkl' not found! Please run train_model.py first.")
    st.stop()

# Parse any pickle structure cleanly into [(name, embedding_array), ...]
def parse_known_faces(data):
    parsed = []
    if isinstance(data, dict):
        # Case 1: {'embeddings': [...], 'labels': [...]} or {'names': [...], 'embeddings': [...]}
        if "embeddings" in data and ("labels" in data or "names" in data):
            embs = data["embeddings"]
            names = data.get("labels", data.get("names"))
            for n, e in zip(names, embs):
                parsed.append((str(n), np.array(e, dtype=np.float32).reshape(1, -1)))
        else:
            # Case 2: {'Radhika': [emb1, emb2, ...]}
            for name, embs in data.items():
                arr = np.array(embs, dtype=np.float32)
                if arr.ndim == 1:
                    parsed.append((str(name), arr.reshape(1, -1)))
                else:
                    for row in arr:
                        parsed.append((str(name), row.reshape(1, -1)))
    elif isinstance(data, (tuple, list)) and len(data) == 2:
        first, second = data[0], data[1]
        # Check which element contains strings (names) and which contains numbers (embeddings)
        if len(first) > 0 and isinstance(first[0], str):
            names, embs = first, second
        else:
            embs, names = first, second
        for n, e in zip(names, embs):
            parsed.append((str(n), np.array(e, dtype=np.float32).reshape(1, -1)))
    return parsed

KNOWN_FACES = parse_known_faces(raw_data)

ATTENDANCE_FILE = "attendance_log.csv"

def mark_attendance(name, confidence):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    
    if not os.path.exists(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=["Name", "Date", "Time", "Confidence_Score", "Status"])
        df.to_csv(ATTENDANCE_FILE, index=False)
        
    df = pd.read_csv(ATTENDANCE_FILE)
    if not ((df["Name"] == name) & (df["Date"] == date_str)).any():
        new_entry = pd.DataFrame([[name, date_str, time_str, round(float(confidence), 3), "Verified"]], 
                                 columns=["Name", "Date", "Time", "Confidence_Score", "Status"])
        df = pd.concat([df, new_entry], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        return True
    return False

def process_image(image_np, threshold=0.363):
    h, w, _ = image_np.shape
    detector.setInputSize((w, h))
    _, faces = detector.detect(image_np)
    
    results = []
    output_img = image_np.copy()
    
    if faces is not None:
        for face in faces:
            box = list(map(int, face[:4]))
            aligned_face = recognizer.alignCrop(image_np, face)
            feature = np.array(recognizer.feature(aligned_face), dtype=np.float32).reshape(1, -1)
            
            best_match = "Unknown"
            highest_score = 0.0
            
            for name, saved_emb in KNOWN_FACES:
                score = recognizer.match(feature, saved_emb, cv2.FaceRecognizerSF_FR_COSINE)
                if score > highest_score:
                    highest_score = score
                    if score >= threshold:
                        best_match = name
            
            color = (0, 255, 0) if best_match != "Unknown" else (0, 0, 255)
            cv2.rectangle(output_img, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), color, 2)
            label = f"{best_match} ({highest_score:.2f})"
            cv2.putText(output_img, label, (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            results.append((best_match, highest_score))
            if best_match != "Unknown":
                mark_attendance(best_match, highest_score)
                
    return output_img, results

st.sidebar.header("⚙️ System Settings")
threshold = st.sidebar.slider("Cosine Similarity Threshold", 0.20, 0.80, 0.363, 0.01)
input_mode = st.sidebar.radio("Select Input Mode:", ["📸 Webcam Snapshot", "🖼️ Upload Image"])

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Detection & Recognition Feed")
    img_file = None
    if input_mode == "📸 Webcam Snapshot":
        img_file = st.camera_input("Take a photo to verify identity")
    else:
        img_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])
        
    if img_file is not None:
        image = Image.open(img_file).convert("RGB")
        img_np = np.array(image)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        
        processed_bgr, matches = process_image(img_bgr, threshold)
        processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
        
        st.image(processed_rgb, caption="Processed Output", use_container_width=True)
        
        if matches:
            for name, score in matches:
                if name != "Unknown":
                    st.success(f"✅ **Recognized:** {name} | **Similarity Score:** {score:.3f} (Attendance Logged)")
                else:
                    st.warning(f"⚠️ **Unknown Face Detected** | Max Score: {score:.3f}")
        else:
            st.info("No face detected in the image.")

with col2:
    st.subheader("📋 Live Attendance Logs")
    if os.path.exists(ATTENDANCE_FILE):
        log_df = pd.read_csv(ATTENDANCE_FILE)
        st.dataframe(log_df, use_container_width=True)
        csv_data = log_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Attendance CSV", csv_data, "attendance_report.csv", "text/csv")
    else:
        st.info("No attendance records yet. Scan a registered face to log entry.")
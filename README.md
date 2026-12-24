# Face Identification and Classification System (CNN-Based)
### 🚀 Live Demo: [VisionGuard AI Attendance System](https://visionguard-attendance-ai.streamlit.app/)
## Project Overview
A Deep Learning-based Face Identification and Classification system built using Python and OpenCV. The system detects human faces in real time, extracts 128-dimensional CNN face embeddings, and classifies individuals as **Recognized** (with their registered name) or **Unknown** across both **Live Camera Input** and **Uploaded Image Input**.

## Tech Stack & Models Used
* **Language:** Python 3
* **Computer Vision Library:** OpenCV (`opencv-contrib-python`), NumPy
* **Face Detection Model:** YuNet CNN (`face_detection_yunet_2023mar.onnx`)
* **Face Feature Extraction (CNN) Model:** SFace Deep Learning CNN (`face_recognition_sface_2021dec.onnx`)
* **Similarity Metric:** Cosine Similarity (Threshold: `0.363`)

## Project Structure
```text
Face_Identification_System/
├── dataset/                              # Collected face images of registered users
├── collect_faces.py                      # Script to capture consent-based face dataset
├── train_model.py                        # Script to preprocess faces & generate 128-D CNN embeddings
├── main.py                               # Main application (Live Camera & Uploaded Image recognition)
├── face_embeddings.pkl                   # Saved CNN face embeddings and user labels
├── face_detection_yunet_2023mar.onnx     # Pre-trained YuNet CNN face detector
├── face_recognition_sface_2021dec.onnx   # Pre-trained SFace CNN embedding extractor
└── README.md                             # Project documentation
```

## Implementation Workflow
1. **Consent-Based Dataset Collection (`collect_faces.py`):** Captures 30 face samples of the registered user and stores them in the `dataset/` directory.
2. **Face Detection:** Uses the YuNet CNN detector to locate faces and draw bounding boxes.
3. **Preprocessing & Resizing:** Aligns detected faces and resizes them to `112x112` pixels.
4. **CNN Embedding Generation (`train_model.py`):** Extracts 128-dimensional numerical feature vectors (embeddings) using the SFace CNN model and saves them in `face_embeddings.pkl`.
5. **Embedding Matching & Classification (`main.py`):** Computes Cosine Similarity between the input face embedding and registered embeddings to output `Person identified` and `Matching result: Recognized / Unknown`.

## How to Run the Project

### 1. Install Required Libraries
```bash
pip install opencv-contrib-python numpy
```

### 2. Collect Face Dataset (Optional if `dataset/` already exists)
```bash
python collect_faces.py
```

### 3. Generate CNN Face Embeddings
```bash
python train_model.py
```

### 4. Run Face Identification System
```bash
python main.py
```
* Enter **`1`** for **Live Camera Input** (Press `q` to quit).
* Enter **`2`** for **Uploaded Image Input** and enter the image filename (e.g., `test.jpg`).

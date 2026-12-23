import cv2
import os
import pickle
import numpy as np

# CNN Models load karein (YuNet Detector + SFace CNN Recognizer)
detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320))
recognizer = cv2.FaceRecognizerSF.create("face_recognition_sface_2021dec.onnx", "")

dataset_path = "dataset"
names = {1: "Radhika"}

registered_embeddings = []
registered_names = []

print("CNN model se face preprocessing aur embeddings generate ho rahi hain...")

for filename in os.listdir(dataset_path):
    if filename.endswith(".jpg"):
        img_path = os.path.join(dataset_path, filename)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Step 3 (Assignment): Preprocess & Resize image to 112x112
        resized_img = cv2.resize(img, (112, 112))
        
        # Face align aur 128-D CNN feature embedding extract karein
        face_feature = recognizer.feature(resized_img)
        
        user_id = int(filename.split(".")[1])
        person_name = names.get(user_id, "Unknown")
        
        registered_embeddings.append(face_feature)
        registered_names.append(person_name)

# Embeddings ko file mein save karein
with open("face_embeddings.pkl", "wb") as f:
    pickle.dump({"embeddings": registered_embeddings, "names": registered_names}, f)

print(f"Total {len(registered_embeddings)} CNN face embeddings successfully save ho gayi hain!")
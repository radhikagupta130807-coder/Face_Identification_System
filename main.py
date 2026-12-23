import cv2
import pickle
import numpy as np

# CNN Models aur saved embeddings load karein
detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320))
recognizer = cv2.FaceRecognizerSF.create("face_recognition_sface_2021dec.onnx", "")

with open("face_embeddings.pkl", "rb") as f:
    data = pickle.load(f)

registered_embeddings = data["embeddings"]
registered_names = data["names"]

def identify_faces(frame):
    h, w, _ = frame.shape
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)

    if faces is not None:
        for face in faces:
            box = list(map(int, face[:4]))
            x, y, bw, bh = box[0], box[1], box[2], box[3]

            # Face crop, preprocess & resize (112x112)
            aligned_face = recognizer.alignCrop(frame, face)
            current_embedding = recognizer.feature(aligned_face)

            best_score = 0.0
            identified_person = "Unknown"

            # Cosine Similarity se registered embeddings ke saath compare karein
            for reg_emb, name in zip(registered_embeddings, registered_names):
                score = recognizer.match(current_embedding, reg_emb, cv2.FaceRecognizerSF_FR_COSINE)
                if score > best_score:
                    best_score = score
                    identified_person = name

            if best_score >= 0.363:
                status = "Recognized"
                color = (0, 255, 0)  # Green
            else:
                identified_person = "Unknown"
                status = "Unknown"
                color = (0, 0, 255)  # Red

            label_person = f"Person identified: {identified_person}"
            label_status = f"Matching result: {status}"

            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            cv2.putText(frame, label_person, (x, max(y - 30, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, label_status, (x, max(y - 10, 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame

print("\n--- Face Identification System (CNN) ---")
print("1. Live Camera Input")
print("2. Uploaded Image Input")
choice = input("Option chunein (1 ya 2): ")

if choice == "1":
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        output_frame = identify_faces(frame)
        cv2.imshow("CNN Face Identification - Q dabakar band karein", output_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

elif choice == "2":
    img_path = input("Image file ka naam likhein (jaise test.jpg): ")
    img = cv2.imread(img_path)
    if img is None:
        print("Error: Image nahi mili! Check karein ki photo isi folder mein hai.")
    else:
        output_img = identify_faces(img)
        cv2.imshow("Uploaded Image Result - Koi bhi key dabakar band karein", output_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
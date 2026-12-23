import cv2
import os

# 'dataset' naam ka folder banayein agar pehle se nahi hai
if not os.path.exists("dataset"):
    os.makedirs("dataset")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

# User ID 1 (aapke liye) aur photo counter
face_id = 1
count = 0

print("Camera ke saamne dekhein. 30 photos click hongi...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        # Detected face ko crop karke dataset folder mein save karein
        cv2.imwrite(f"dataset/User.{face_id}.{count}.jpg", gray[y:y+h, x:x+w])
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f"Photo: {count}/30", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("Collecting Faces", frame)

    # 'q' dabane par ya 30 photos poori hone par ruk jayein
    if cv2.waitKey(100) & 0xFF == ord('q') or count >= 30:
        break

print("30 photos successfully save ho gayi hain!")
cap.release()
cv2.destroyAllWindows()
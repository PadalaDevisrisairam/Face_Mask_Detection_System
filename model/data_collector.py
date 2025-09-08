import cv2
import os

# Path where to save dataset
DATASET_DIR = "my_dataset"
CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]

# Create folders if they don't exist
for cls in CLASSES:
    os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Select class
print("Choose class to capture:")
for i, cls in enumerate(CLASSES):
    print(f"{i}: {cls}")
class_idx = int(input("Enter class number: "))
label = CLASSES[class_idx]

# Start webcam
cap = cv2.VideoCapture(0)
count = 0

print(f"[INFO] Capturing images for '{label}'. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (224, 224))  # Resize for MobileNetV2
        save_path = os.path.join(DATASET_DIR, label, f"{label}_{count}.png")
        cv2.imwrite(save_path, face)
        count += 1

        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Saved: {count}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("Capturing Dataset", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"[INFO] Captured {count} images for '{label}'.")

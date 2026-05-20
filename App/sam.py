import torch
import cv2
import numpy as np
from mtcnn import MTCNN
from facenet_pytorch import InceptionResnetV1
import pickle
import time
from PIL import Image

# Check OpenCV installation
print(f"OpenCV version: {cv2.__version__}")

# Initialize face detector and embedder
detector = MTCNN()
facenet = InceptionResnetV1(pretrained='vggface2').eval()

# Load classifier and label encoder
with open('models/Face_classifier.pkl', 'rb') as f:
    classifier = pickle.load(f)
with open('models/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

image_size = (160, 160)

def preprocess_face(face_img):
    face = Image.fromarray(face_img).resize(image_size)
    face = np.array(face).astype('float32')
    face = (face - 127.5) / 128.0
    return face

def get_embedding(face):
    face = np.expand_dims(face, axis=0)  # (1, H, W, C)
    face = torch.from_numpy(face.transpose(0, 3, 1, 2)).float()  # (1, C, H, W)
    embedding = facenet(face).detach().numpy()
    return embedding[0]

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# State variables
face_detected_time = None
face_locked = None
label_display = ""
color_display = (0, 255, 0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(frame_rgb)

    if faces:
        face = faces[0]  # Consider only the first detected face
        x, y, w, h = face['box']
        confidence = face['confidence']

        if confidence > 0.95:
            current_time = time.time()

            # Lock the face once for 10 seconds
            if face_locked is None:
                face_detected_time = current_time
                face_locked = (x, y, w, h)
                label_display = ""
                color_display = (0, 255, 255)  # waiting
            elif current_time - face_detected_time >= 10 and label_display == "":
                face_img = frame_rgb[y:y+h, x:x+w]
                processed_face = preprocess_face(face_img)
                embedding = get_embedding(processed_face)
                prob = classifier.predict_proba([embedding])[0]
                max_prob = np.max(prob)

                if max_prob > 0.8:
                    label_idx = np.argmax(prob)
                    label_display = label_encoder.inverse_transform([label_idx])[0]
                    color_display = (0, 255, 0)
                else:
                    label_display = "Intruder"
                    color_display = (0, 0, 255)

            # Draw box and label
            x, y, w, h = face_locked
            cv2.rectangle(frame, (x, y), (x+w, y+h), color_display, 2)
            if label_display != "":
                cv2.putText(frame, label_display, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_display, 2)

    else:
        # Reset when no face
        face_detected_time = None
        face_locked = None
        label_display = ""
        color_display = (0, 255, 0)

    cv2.imshow('Face Recognition (Wait 10s)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

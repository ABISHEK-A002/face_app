import cv2
import numpy as np
from mtcnn import MTCNN
from facenet_pytorch import InceptionResnetV1
import pickle
import tensorflow as tf
from PIL import Image
detector = MTCNN()
facenet = InceptionResnetV1(pretrained='vggface2').eval()
with open('models/Face_classifier.pkl', 'rb') as f:
    classifier = pickle.load(f)
with open('models/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

image_size = (160, 160)

def preprocess_face(face_img):
    face = Image.fromarray(face_img).resize(image_size)
    face = np.array(face)
    face = face.astype('float32')
    face = (face - 127.5) / 128.0
    return face

def get_embedding(face):
    face = np.expand_dims(face, axis=0)
    face = tf.convert_to_tensor(face.transpose(0, 3, 1, 2))
    embedding = facenet(face).numpy()
    return embedding[0]

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break
    
    # Convert to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detect faces
    faces = detector.detect_faces(frame_rgb)
    
    for face in faces:
        x, y, w, h = face['box']
        confidence = face['confidence']
        
        if confidence > 0.95:  # Confidence threshold
            # Extract face
            face_img = frame_rgb[y:y+h, x:x+w]
            
            # Preprocess and get embedding
            processed_face = preprocess_face(face_img)
            embedding = get_embedding(processed_face)
            
            # Predict
            prob = classifier.predict_proba([embedding])[0]
            max_prob = np.max(prob)
            if max_prob > 0.8:  # Probability threshold
                label_idx = np.argmax(prob)
                label = label_encoder.inverse_transform([label_idx])[0]
                color = (0, 255, 0)  # Green for family members
                text = label
            else:
                color = (0, 0, 255)  # Red for intruders
                text = "Intruder"
            
            # Draw bounding box and label
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    
    # Display frame
    cv2.imshow('Face Detection', frame)
    
    # Break on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
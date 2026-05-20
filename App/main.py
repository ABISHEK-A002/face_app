import os
import cv2
import numpy as np
import torch
from mtcnn import MTCNN
from facenet_pytorch import InceptionResnetV1
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from PIL import Image
import pickle
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Initialize MTCNN and FaceNet
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
detector = MTCNN()
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Dataset path
dataset_dir = 'dataset'
image_size = (160, 160)

# Albumentations Data Augmentation
augmentations = A.Compose([
    A.Rotate(limit=20, p=0.5),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.5),
    A.Resize(160, 160),
])

def load_and_preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Cannot load image at {image_path}")
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    faces = detector.detect_faces(img_rgb)
    if len(faces) == 0:
        print(f"No faces detected in {image_path}")
        return None
    
    x, y, w, h = faces[0]['box']
    x, y = max(0, x), max(0, y)
    face = img_rgb[y:y+h, x:x+w]
    face = cv2.resize(face, image_size)
    return face

def get_embeddings(face_np):
    # Normalize and convert to tensor
    face_np = face_np.astype('float32') / 255.0
    face_np = (face_np - 0.5) / 0.5  # Normalize to [-1, 1]
    face_np = np.transpose(face_np, (2, 0, 1))  # (C, H, W)
    face_tensor = torch.tensor(face_np).unsqueeze(0).to(device)  # (1, C, H, W)
    
    with torch.no_grad():
        embedding = facenet(face_tensor)
    return embedding.squeeze(0).cpu().numpy()

# Load dataset
X, y = [], []
labels = os.listdir(dataset_dir)
valid_extensions = ('.jpg', '.jpeg', '.png')

for label in labels:
    label_dir = os.path.join(dataset_dir, label)
    if not os.path.isdir(label_dir):
        continue

    for img_name in os.listdir(label_dir):
        if not img_name.lower().endswith(valid_extensions):
            continue
        
        img_path = os.path.join(label_dir, img_name)
        face = load_and_preprocess_image(img_path)
        if face is None:
            continue
        
        # Augment and get embeddings
        for _ in range(5):
            augmented = augmentations(image=face)['image']
            embedding = get_embeddings(augmented)
            X.append(embedding)
            y.append(label)
        
        # Original image
        embedding = get_embeddings(face)
        X.append(embedding)
        y.append(label)

if len(X) == 0:
    print("No valid images found.")
    exit()

X = np.array(X)
y = np.array(y)

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Train SVM classifier
classifier = SVC(kernel='linear', probability=True)
classifier.fit(X_train, y_train)

# Evaluate
accuracy = classifier.score(X_test, y_test)
print(f"Model Accuracy: {accuracy:.2f}")

# Save model and label encoder
model_dir = 'models'
os.makedirs(model_dir, exist_ok=True)

with open(os.path.join(model_dir, 'Face_classifier.pkl'), 'wb') as f:
    pickle.dump(classifier, f)

with open(os.path.join(model_dir, 'label_encoder.pkl'), 'wb') as f:
    pickle.dump(label_encoder, f)

print("Model saved successfully.")

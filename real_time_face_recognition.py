# Facialytics - Real-Time Face Recognition (DB-centric, no training script required)
import cv2
import sqlite3
import pickle
import numpy as np
from keras_facenet import FaceNet

DB_PATH = "face_recognition.db"
IMAGE_SIZE = (160, 160)
SIMILARITY_THRESHOLD = 0.5  # Cosine similarity threshold to detect known faces

# --- Ensure faces table exists ---
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
cursor.execute('''
CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    embedding BLOB NOT NULL
)
''')
conn.commit()
conn.close()

print("⚙️ Loading FaceNet model...")
embedder = FaceNet()
print("✅ FaceNet model loaded.\n")

# Load embeddings and names from DB
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
cursor.execute("SELECT name, embedding FROM faces")
data = cursor.fetchall()
conn.close()

if not data:
    print("⚠️ No face embeddings found in DB. Add faces using the GUI first.")
    names = []
    embeddings = []
else:
    names = [row[0] for row in data]
    embeddings = [pickle.loads(row[1]) for row in data]
    print(f"✅ Loaded {len(names)} faces from DB.")

# Initialize webcam
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("❌ Cannot open webcam.")
    exit(1)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
print("🎥 Starting real-time face recognition. Press 'q' to quit.")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, IMAGE_SIZE)
        embedding = embedder.embeddings(np.expand_dims(face_resized, axis=0))[0]

        label = "Unknown"
        score = 0

        if embeddings:
            # Compute cosine similarity with all stored embeddings
            sims = [np.dot(embedding, db_emb) / (np.linalg.norm(embedding) * np.linalg.norm(db_emb)) for db_emb in embeddings]
            best_idx = np.argmax(sims)
            score = sims[best_idx]
            if score > SIMILARITY_THRESHOLD:
                label = names[best_idx]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} ({score:.2f})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Real-Time Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
print("👋 Face recognition session ended.")

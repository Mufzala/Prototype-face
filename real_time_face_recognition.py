# Facialytics - Real-Time Face Recognition (DB-centric, no training script required)
import os
import cv2
import sqlite3
import pickle
import numpy as np

# --- Try to import FaceNet, otherwise use a lightweight fallback embedder ---
try:
    from keras_facenet import FaceNet

    class Embedder:
        def __init__(self, cache_folder=None):
            kwargs = {}
            if cache_folder:
                kwargs['cache_folder'] = cache_folder
            # If this line hangs because of a download, consider providing a local cache folder
            # or manually placing the .h5 file there. The script will attempt to load FaceNet.
            self.model = FaceNet(**kwargs)

        def embed(self, img_rgb):
            # Expecting img_rgb as HxWx3 RGB (values 0-255)
            emb = self.model.embeddings(np.expand_dims(img_rgb, axis=0))[0]
            return np.array(emb, dtype=np.float32)

    FACE_NET_AVAILABLE = True
    print("✅ keras-facenet imported: real FaceNet will be used if weights are present.")
except Exception as e:
    # Fallback embedder: deterministic, fast, and requires only OpenCV + numpy
    print("[Warning] keras-facenet not available or failed to initialize.")
    print("[Warning] Falling back to lightweight local embedder (quick demo-mode).")
    print("[Warning] This fallback is NOT as accurate as FaceNet but lets the app run immediately.")
    # print exception details for debugging
    print("Import/Init error:", repr(e))

    class Embedder:
        def __init__(self, cache_folder=None):
            # Nothing to load
            pass

        def embed(self, img_rgb):
            # Simple deterministic embedding:
            # - resize to small size, normalize, flatten
            # - output dtype float32
            small = cv2.resize(img_rgb, (64, 64), interpolation=cv2.INTER_AREA)
            arr = small.astype(np.float32) / 255.0
            return arr.ravel().astype(np.float32)

    FACE_NET_AVAILABLE = False

# ---------------- Configuration ----------------
DB_PATH = "face_recognition.db"
IMAGE_SIZE = (160, 160)
SIMILARITY_THRESHOLD = 0.5  # Cosine similarity threshold to detect known faces

# If you want to force FaceNet to use a specific cache folder (where you placed the .h5),
# set CACHE_FOLDER to that path (or leave None).
CACHE_FOLDER = None  # e.g. r"C:\temp\facenet_cache"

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

print("⚙️ Initializing embedder...")
try:
    embedder = Embedder(cache_folder=CACHE_FOLDER) if FACE_NET_AVAILABLE else Embedder()
    print("✅ Embedder ready.\n")
except Exception as e:
    print("[Error] Failed to initialize embedder:", e)
    print("Exiting.")
    raise

# Load embeddings and names from DB
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
cursor.execute("SELECT name, embedding FROM faces")
data = cursor.fetchall()
conn.close()

names = []
embeddings = []

if not data:
    print("⚠️ No face embeddings found in DB. Add faces using the GUI first.")
else:
    for row in data:
        name = row[0]
        try:
            emb = pickle.loads(row[1])
            emb = np.array(emb, dtype=np.float32)
            # Check compatibility: only keep embeddings with same dimension as current embedder
            test_img_dummy = np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8)
            current_emb = embedder.embed(test_img_dummy)
            if emb.shape == current_emb.shape:
                names.append(name)
                embeddings.append(emb)
            else:
                print(f"[Warning] Skipping stored embedding for '{name}' due to shape mismatch "
                      f"(stored {emb.shape} != current {current_emb.shape}).")
        except Exception as e:
            print(f"[Warning] Failed to load embedding for '{name}':", e)

    if names:
        print(f"✅ Loaded {len(names)} faces from DB.")
    else:
        print("⚠️ No compatible embeddings loaded from DB (shape mismatch or errors).")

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
        # Expand box slightly (optional) and clip to frame
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])

        face = frame[y1:y2, x1:x2]
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # Resize to the expected size for embedding (FaceNet expects 160x160 in your code)
        try:
            face_resized = cv2.resize(face_rgb, IMAGE_SIZE)
        except Exception:
            # fallback to original face if resize fails
            face_resized = face_rgb

        # Get embedding from embedder API
        try:
            embedding = embedder.embed(face_resized)
        except Exception as e:
            print("[Error] embedder failed on current face:", e)
            embedding = None

        label = "Unknown"
        score = 0.0

        if embedding is not None and embeddings:
            # Compute cosine similarity with all stored embeddings (only if shapes match)
            sims = []
            for db_emb in embeddings:
                try:
                    if embedding.shape != db_emb.shape:
                        sims.append(-1.0)
                        continue
                    sim = np.dot(embedding, db_emb) / (np.linalg.norm(embedding) * np.linalg.norm(db_emb) + 1e-10)
                    sims.append(float(sim))
                except Exception:
                    sims.append(-1.0)
            sims = np.array(sims, dtype=np.float32)
            best_idx = int(np.argmax(sims))
            score = float(sims[best_idx])
            if score > SIMILARITY_THRESHOLD:
                label = names[best_idx]

        # Draw UI
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} ({score:.2f})", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Real-Time Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
print("👋 Face recognition session ended.")
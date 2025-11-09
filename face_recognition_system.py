# Facialytics - Real-time Face Recognition
import cv2
import numpy as np
import sqlite3
import base64
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine
import os # Added for path checks

DB_PATH = "face_recognition.db"
IMAGE_SIZE = (160, 160)
SIMILARITY_THRESHOLD = 0.5  # lower = stricter match
embedder = FaceNet()

# --- DATABASE MANAGEMENT ---

def setup_db(db_path=DB_PATH):
    """Ensures the 'faces' table exists."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            name TEXT NOT NULL PRIMARY KEY,
            embedding TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def save_face(name, embedding, db_path=DB_PATH):
    """
    Saves a face embedding to the database.
    This function correctly encodes the numpy array bytes to a Base64 string.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Correct step 1: Convert numpy array to raw bytes
    raw_bytes = embedding.tobytes()
    
    # Correct step 2: Encode raw bytes to Base64 string for storage in TEXT field
    base64_data = base64.b64encode(raw_bytes).decode('utf-8')
    
    try:
        cursor.execute("INSERT INTO faces (name, embedding) VALUES (?, ?)", (name, base64_data))
        conn.commit()
        print(f"✅ Face for {name} saved successfully.")
    except sqlite3.IntegrityError:
        print(f"⚠️ Face for {name} already exists. Skipping insertion.")
    except Exception as e:
        print(f"❌ Error saving face for {name}: {e}")
        
    conn.close()

# Fetch embeddings from DB
def fetch_faces(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name, embedding FROM faces")
    
    data = []
    for row in cursor.fetchall():
        face_name = row[0]
        base64_string = row[1]
        
        try:
            # 1. Decode the Base64 string back into raw bytes
            embedding_bytes = base64.b64decode(base64_string)
            
            # 2. Use np.frombuffer on the raw bytes. This will now work correctly 
            #    if the data was saved using the new `save_face` function.
            embedding = np.frombuffer(embedding_bytes, dtype=np.float32)
            
            # Basic validation: FaceNet produces 512-dimensional embeddings
            if embedding.shape[0] != 512:
                 raise ValueError(f"Expected 512 dimensions, got {embedding.shape[0]}.")
                 
            data.append((face_name, embedding))
        
        except (TypeError, ValueError, AttributeError) as e:
            # This is where your current error comes from, indicating corruption 
            # in the existing database entries.
            print(f"⚠️ Error processing embedding for {face_name}: {e}. Entry likely corrupted.")
            continue 
            
    conn.close()
    return data

# --- FACE RECOGNITION LOGIC ---

# Recognize faces in a frame
def recognize_face(frame, db_faces):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Ensure model is ready (important for first-run performance)
    if 'model_initialized' not in globals():
        global model_initialized
        # Run a dummy prediction to initialize the Keras/TensorFlow backend
        # This is where the CUDA error might first appear.
        try:
            embedder.embeddings(np.zeros((1, 160, 160, 3)))
        except Exception as e:
             # Catching the initialization error so the program can proceed on CPU if needed
             print(f"An error occurred during model initialization (likely CUDA/GPU): {e}")

        model_initialized = True
    
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        
        # Check if the face region is valid before processing
        if face.size == 0:
            continue
            
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, IMAGE_SIZE)
        
        # Facenet expects inputs normalized (0-255), which it handles internally
        embedding = embedder.embeddings(np.expand_dims(face_resized, axis=0))[0]

        # Compare with DB
        name = "Unknown"
        min_dist = 1.0
        for db_name, db_embedding in db_faces:
            # Check if embedding dimensions match before calculating distance
            if embedding.shape == db_embedding.shape:
                dist = cosine(embedding, db_embedding)
                if dist < min_dist and dist < SIMILARITY_THRESHOLD:
                    min_dist = dist
                    name = db_name

        # Draw rectangle + label
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return frame

# Live webcam recognition
def live_face_recognition():
    db_faces = fetch_faces()
    if not db_faces:
        print("❌ No valid faces found in DB. You must run a separate script/UI to enroll faces.")
        return

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("❌ Error: Could not open webcam.")
        return
        
    print(f"🚀 Starting real-time recognition with {len(db_faces)} enrolled faces. Press 'q' to quit.")

    while True:
        ret, frame = cam.read()
        if not ret:
            print("❌ Failed to grab frame.")
            break
            
        frame = recognize_face(frame, db_faces)
        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    print("🛑 Session ended.")

if __name__ == "__main__":
    # Ensure the table is set up before trying to fetch data
    setup_db() 
    live_face_recognition()
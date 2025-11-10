# Facialytics (Advanced face recognition system with real Time detection )
import sqlite3
import numpy as np
import pickle
import os

DB_PATH = "face_recognition.db"

def initialize_database(db_path=DB_PATH):
    """Create the faces table if it doesn't exist."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            embedding BLOB NOT NULL
        )
    """)
    conn.commit()
    conn.close()
    print("Database initialized successfully at:", os.path.abspath(db_path))

def insert_face(name, embedding, db_path=DB_PATH):
    """Insert a face embedding (numpy array) into the DB."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    # store pickled embedding as binary
    cursor.execute(
        "INSERT INTO faces (name, embedding) VALUES (?, ?)",
        (name, sqlite3.Binary(pickle.dumps(embedding)))
    )
    conn.commit()
    conn.close()
    print(f"Face data for {name} inserted successfully.")

def fetch_faces(db_path=DB_PATH):
    """Return list of tuples: (id, name, embedding_numpy_array)."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, embedding FROM faces")
    rows = cursor.fetchall()
    data = []
    for row in rows:
        fid, name, emb_blob = row
        try:
            emb = pickle.loads(emb_blob)
        except Exception:
            emb = None
        data.append((fid, name, emb))
    conn.close()
    return data

def update_face_name(face_id, new_name, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("UPDATE faces SET name = ? WHERE id = ?", (new_name, face_id))
    conn.commit()
    conn.close()
    print(f"Updated face ID {face_id} to new name: {new_name}.")

def delete_face(face_id, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM faces WHERE id = ?", (face_id,))
    conn.commit()
    conn.close()
    print(f"Deleted face ID {face_id} from the database.")

if __name__ == "__main__":
    initialize_database()
    # Example usage
    sample_embedding = np.random.rand(128)  # Simulated embedding
    insert_face("John Doe", sample_embedding)
    all_faces = fetch_faces()
    print("All faces (id, name, embedding_shape_or_None):")
    for fid, name, emb in all_faces:
        print(fid, name, None if emb is None else getattr(emb, "shape", "np_array"))


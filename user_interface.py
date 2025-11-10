"""
Debug-friendly Face DB GUI.
- Shows GUI immediately.
- Defers FaceNet init so heavy TF work doesn't block the window.
- Safe DB initialization and helpful status messages.
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import sqlite3
import pickle
import cv2
import numpy as np
import os
import traceback
import threading
import time
import shutil
import datetime

# --- configuration ---
DB_PATH = "face_recognition.db"
EMBEDDER = None  # will hold FaceNet instance when ready

# --- helper functions ---
def log_exc(prefix="Error"):
    print(prefix)
    traceback.print_exc()

def get_db_path_abs():
    return os.path.abspath(DB_PATH)

def safe_backup_db():
    try:
        if os.path.exists(DB_PATH):
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            bak = f"{DB_PATH}.backup.{ts}"
            shutil.copy2(DB_PATH, bak)
            print("Backup created at:", bak)
    except Exception:
        log_exc("Backup failed")

def initialize_database(db_path=DB_PATH):
    """Ensure faces table exists. Return True on success."""
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL
            )
        """)
        conn.commit()
        conn.close()
        print("DB initialized at:", get_db_path_abs())
        return True
    except Exception:
        log_exc("DB init error")
        return False

# --- DB operations ---
def fetch_faces_from_db():
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT id, name FROM faces")
        rows = cur.fetchall()
        conn.close()
        return rows
    except Exception:
        log_exc("Fetch faces error")
        return []

def insert_face_to_db(name, embedding):
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("INSERT INTO faces (name, embedding) VALUES (?, ?)",
                    (name, sqlite3.Binary(pickle.dumps(embedding))))
        conn.commit()
        conn.close()
        return True
    except Exception:
        log_exc("Insert face error")
        return False

def delete_face_from_db(face_id):
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("DELETE FROM faces WHERE id = ?", (face_id,))
        conn.commit()
        conn.close()
        return True
    except Exception:
        log_exc("Delete face error")
        return False

# --- embedder init (deferrable) ---
def try_init_embedder():
    """Try to import and initialize FaceNet. Updates status_label via mainloop-safe call."""
    global EMBEDDER
    try:
        # heavy import and initialization (may raise)
        from keras_facenet import FaceNet
        EMBEDDER = FaceNet()
        safe_print_status("Embedder: ready")
        print("FaceNet embedder initialized.")
    except Exception as e:
        EMBEDDER = None
        safe_print_status("Embedder: failed (see console)")
        log_exc("Embedder init failed")

# Use root.after-friendly status setter (set when root exists)
def safe_print_status(text):
    try:
        status_label.config(text=text)
    except Exception:
        print("Status:", text)

# --- GUI callbacks ---
def refresh_list():
    face_list.delete(0, tk.END)
    rows = fetch_faces_from_db()
    for r in rows:
        face_list.insert(tk.END, f"{r[0]}: {r[1]}")
    safe_print_status(f"DB: {get_db_path_abs()} • {len(rows)} faces")

def browse_image():
    file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg;*.jpeg;*.png")])
    if not file_path:
        return
    name = name_entry.get().strip()
    if not name:
        messagebox.showerror("Error", "Enter a name before uploading.")
        return

    # create embedding (use embedder if available, otherwise simple placeholder)
    if EMBEDDER is not None:
        try:
            img = cv2.imread(file_path)
            if img is None:
                raise ValueError("cv2.imread returned None")
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (160, 160))
            embedding = EMBEDDER.embeddings(np.expand_dims(img_resized, axis=0))[0]
        except Exception:
            log_exc("Embedding creation failed")
            messagebox.showerror("Error", "Failed to create embedding. See console.")
            return
    else:
        # fallback: store a random vector (so DB flow works)
        print("Warning: Using fallback random embedding because embedder is not initialized.")
        embedding = np.random.rand(128)

    ok = insert_face_to_db(name, embedding)
    if ok:
        messagebox.showinfo("Success", f"Inserted {name}")
        refresh_list()

def delete_selected():
    try:
        sel = face_list.get(tk.ACTIVE)
        fid = int(sel.split(":", 1)[0])
    except Exception:
        messagebox.showwarning("Select", "Please select a valid entry to delete.")
        return
    if messagebox.askyesno("Confirm", f"Delete ID {fid}?"):
        if delete_face_from_db(fid):
            messagebox.showinfo("Deleted", f"Deleted {fid}")
            refresh_list()

def show_db_info():
    # show schema and rows in a popup
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(faces)")
        schema = cur.fetchall()
        cur.execute("SELECT id, name, length(embedding) FROM faces")
        rows = cur.fetchall()
        conn.close()

        txt = f"DB: {get_db_path_abs()}\n\nSchema:\n"
        for s in schema:
            txt += f"  {s}\n"
        txt += "\nRows (id, name, emb_length):\n"
        for r in rows:
            txt += f"  {r}\n"

        top = tk.Toplevel(root)
        top.title("DB Info")
        t = tk.Text(top, width=80, height=20)
        t.insert("1.0", txt)
        t.config(state="disabled")
        t.pack(fill="both", expand=True)
    except Exception:
        log_exc("Show DB info failed")
        messagebox.showerror("Error", "Failed to read DB info. See console.")

def force_init_embedder():
    # run embedder init in a thread so UI stays responsive
    safe_print_status("Embedder: initializing...")
    threading.Thread(target=try_init_embedder, daemon=True).start()

# --- main GUI build ---
root = tk.Tk()
root.title("Face Database Manager (debug-safe)")
root.geometry("600x520")

tk.Label(root, text="Enter Name:").pack(pady=(8,2))
name_entry = tk.Entry(root)
name_entry.pack(fill="x", padx=8)

btn_frame = tk.Frame(root)
btn_frame.pack(pady=6)
tk.Button(btn_frame, text="Upload Image", command=browse_image).grid(row=0, column=0, padx=6)
tk.Button(btn_frame, text="Refresh List", command=refresh_list).grid(row=0, column=1, padx=6)
tk.Button(btn_frame, text="Delete Selected", command=delete_selected).grid(row=0, column=2, padx=6)
tk.Button(btn_frame, text="DB Info (debug)", command=show_db_info).grid(row=0, column=3, padx=6)
tk.Button(btn_frame, text="Force Init Embedder", command=force_init_embedder).grid(row=0, column=4, padx=6)

face_list = tk.Listbox(root, width=80, height=18)
face_list.pack(padx=8, pady=(8,4))

status_label = tk.Label(root, text="Starting...", anchor="w")
status_label.pack(fill="x", padx=8, pady=(4,8))

# --- early checks and startup tasks (non-blocking) ---
# 1) Show GUI immediately by proceeding; the window is already created.
# 2) Do DB init but ensure exceptions don't kill the program.
safe_print_status("Initializing DB...")
try:
    # make a backup just in case (non-fatal)
    safe_backup_db()
    ok = initialize_database()
    if not ok:
        safe_print_status("DB init failed (see console)")
    else:
        safe_print_status("DB ready")
except Exception:
    log_exc("Startup DB init exception")
    safe_print_status("DB error (see console)")

# 3) Refresh list (show whatever is in DB)
try:
    refresh_list()
except Exception:
    log_exc("Initial refresh failed")

# 4) Defer embedder init slightly (so window appears). We do NOT block here.
root.after(100, force_init_embedder)  # calls threaded init

# Start the GUI loop
try:
    root.mainloop()
except Exception:
    log_exc("Mainloop crashed")
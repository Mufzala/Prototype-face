import tkinter as tk
from tkinter import filedialog, messagebox
import sqlite3
import pickle
import cv2
import numpy as np
from keras_facenet import FaceNet
from PIL import Image, ImageTk

DB_PATH = "face_recognition.db"
embedder = FaceNet()

def insert_face(name, image_path):
    img = cv2.imread(image_path)
    if img is None:
        messagebox.showerror("Error", "Invalid image.")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (160, 160))
    embedding = embedder.embeddings(np.expand_dims(img_resized, axis=0))[0]

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO faces (name, embedding) VALUES (?, ?)", (name, pickle.dumps(embedding)))
    conn.commit()
    conn.close()
    messagebox.showinfo("Success", f"Face data for {name} inserted successfully.")
    refresh_list()

def fetch_faces():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name FROM faces")
    data = cursor.fetchall()
    conn.close()
    return data

def delete_face(face_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM faces WHERE id = ?", (face_id,))
    conn.commit()
    conn.close()
    refresh_list()
    messagebox.showinfo("Deleted", f"Deleted face ID {face_id}.")

def browse_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")])
    if file_path:
        name = name_entry.get()
        if not name:
            messagebox.showerror("Error", "Enter a name.")
            return
        insert_face(name, file_path)

def refresh_list():
    face_list.delete(0, tk.END)
    for face in fetch_faces():
        face_list.insert(tk.END, f"{face[0]}: {face[1]}")

# GUI
root = tk.Tk()
root.title("Face Database Manager")
root.geometry("500x500")

tk.Label(root, text="Enter Name:").pack()
name_entry = tk.Entry(root)
name_entry.pack()

tk.Button(root, text="Upload Image", command=browse_image).pack()
face_list = tk.Listbox(root, width=50)
face_list.pack()
tk.Button(root, text="Delete Selected", command=lambda: delete_face(int(face_list.get(tk.ACTIVE).split(':')[0]))).pack()
tk.Button(root, text="Refresh List", command=refresh_list).pack()

refresh_list()
root.mainloop()

import os
import cv2
import numpy as np
from deepface import DeepFace

class FaceAuthenticator:
    def __init__(self, known_faces_dir="known_faces"):
        self.known_embeddings = []
        self.known_names = []

        print("[INFO] Loading known faces...")

        for file in os.listdir(known_faces_dir):
            path = os.path.join(known_faces_dir, file)
            name = file.split(".")[0]

            try:
                embedding = DeepFace.represent(
                    img_path=path,
                    model_name="Facenet",
                    enforce_detection=False
                )[0]["embedding"]

                self.known_embeddings.append(np.array(embedding))
                self.known_names.append(name)

                print(f"[LOADED] {name}")

            except Exception as e:
                print(f"[ERROR] Skipping {file}: {e}")

        print("[INFO] Face database ready")

    def cosine_similarity(self, a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def authenticate(self, frame):
        results = []

        try:
            faces = DeepFace.extract_faces(
                img_path=frame,
                detector_backend="opencv",  
                enforce_detection=False
            )
        except Exception as e:
            print(f"[ERROR] Face extraction failed: {e}")
            return results

        for face in faces:
            x, y, w, h = face["facial_area"].values()
            face_img = face["face"]

            try:
                embedding = DeepFace.represent(
                    img_path=face_img,
                    model_name="Facenet",
                    enforce_detection=False
                )[0]["embedding"]

                embedding = np.array(embedding)

                best_match = "Unknown"
                best_score = -1

                for known_emb, name in zip(self.known_embeddings, self.known_names):
                    score = self.cosine_similarity(embedding, known_emb)

                    if score > best_score:
                        best_score = score
                        best_match = name

                # 🔥 Threshold tuning (critical)
                if best_score < 0.5:
                    best_match = "Unknown"

                print(f"[DEBUG] Match: {best_match}, Score: {best_score:.3f}")

                results.append({
                    "name": best_match,
                    "bbox": (x, y, x + w, y + h)
                })

            except Exception as e:
                print(f"[ERROR] Embedding failed: {e}")
                continue

        return results
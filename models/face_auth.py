from deepface import DeepFace
import os
import cv2

class FaceAuthenticator:
    def __init__(self, known_faces_dir="known_faces"):
        self.known_faces = []

        for file in os.listdir(known_faces_dir):
            path = os.path.join(known_faces_dir, file)
            name = file.split(".")[0]

            self.known_faces.append({
                "name": name,
                "path": path
            })

    def authenticate(self, frame):
        results = []

        # Detect faces using OpenCV (DeepFace will also detect internally)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]

            name = "Unknown"

            for known in self.known_faces:
                try:
                    result = DeepFace.verify(
                        face_img,
                        known["path"],
                        enforce_detection=False
                    )

                    if result["verified"]:
                        name = known["name"]
                        break

                except:
                    continue

            results.append({
                "name": name,
                "bbox": (x, y, x+w, y+h)
            })

        return results
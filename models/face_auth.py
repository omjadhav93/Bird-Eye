import face_recognition
import os

class FaceAuthenticator:
    def __init__(self, known_faces_dir="known_faces"):
        self.known_encodings = []
        self.known_names = []

        for file in os.listdir(known_faces_dir):
            path = os.path.join(known_faces_dir, file)

            img = face_recognition.load_image_file(path)
            enc = face_recognition.face_encodings(img)

            if enc:
                self.known_encodings.append(enc[0])
                self.known_names.append(file.split(".")[0])

    def authenticate(self, frame):
        rgb = frame[:, :, ::-1]

        face_locations = face_recognition.face_locations(rgb)
        face_encodings = face_recognition.face_encodings(rgb, face_locations)

        results = []

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):

            matches = face_recognition.compare_faces(self.known_encodings, face_encoding)
            name = "Unknown"

            if True in matches:
                name = self.known_names[matches.index(True)]

            results.append({
                "name": name,
                "bbox": (left, top, right, bottom)
            })

        return results
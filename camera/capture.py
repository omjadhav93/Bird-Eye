import cv2

class Camera:

    def __init__(self, device=0):
        self.cap = cv2.VideoCapture(device)

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def release(self):
        self.cap.release()
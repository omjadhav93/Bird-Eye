import cv2

import os

class Camera:

    def __init__(self, device="http://100.76.234.211:8080/video"):
        if device is None:
            device = os.path.join(os.path.dirname(__file__), "uri138.mp4")
        self.cap = cv2.VideoCapture(device)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def get_frame(self):
        if not self.cap.isOpened():
            print("Stream not opened")
            return None

        ret, frame = self.cap.read()

        if not ret:
            print("Frame grab failed")
            return None

        return frame

    def release(self):
        self.cap.release()
import cv2

class Camera:

    def __init__(self, device="rtsp://100.83.170.66:8080/h264_pcm.sdp"):
        self.cap = cv2.VideoCapture(device)

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def release(self):
        self.cap.release()
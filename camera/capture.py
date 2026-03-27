import cv2

class Camera:

    def __init__(self, device="rtsp://100.83.170.66:8080/h264_pcm.sdp"):
        self.cap = cv2.VideoCapture(device, cv2.CAP_FFMPEG)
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
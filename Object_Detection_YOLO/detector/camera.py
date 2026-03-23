import cv2
import time
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # auto-download

ALERT_OBJECT = "person"  # change here


class VideoCamera:
    def __init__(self):
        self.video = cv2.VideoCapture(0)
        self.prev_time = 0

    def __del__(self):
        self.video.release()

    def get_frame(self):
        success, frame = self.video.read()

        if not success:
            return None

        # YOLO detection
        results = model(frame)

        detected_objects = []

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                detected_objects.append(label)

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        # ALERT
        if ALERT_OBJECT in detected_objects:
            cv2.putText(
                frame,
                "ALERT: PERSON DETECTED!",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3,
            )

        # FPS Calculation
        curr_time = time.time()
        fps = 1 / (curr_time - self.prev_time) if self.prev_time != 0 else 0
        self.prev_time = curr_time

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2,
        )

        _, jpeg = cv2.imencode(".jpg", frame)
        return jpeg.tobytes()

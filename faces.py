import cv2
import time
import threading
import torch
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from copy import deepcopy

model_path = r"runs\detect\wider_face_yolov8n\weights\best.pt"

model = YOLO(model_path)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    model.to("cuda")
    print("Running on GPU")
else:
    print("Running on CPU")

tracker = DeepSort(
    max_age=15,               
    n_init=2,
    max_cosine_distance=0.4,
    embedder="mobilenet",
    half=False,
    max_iou_distance=0.7,
    nn_budget=100            
)

last_detections = []
frame_for_detector = None
detector_ready = True
lock = threading.Lock()

MIN_CONF = 0.45

def detector_thread():
    global frame_for_detector, last_detections, detector_ready

    while True:
        time.sleep(0.001)
        with lock:
            if frame_for_detector is None or not detector_ready:
                continue
            frame = frame_for_detector.copy()
            frame_for_detector = None
            detector_ready = False

        try:
            with torch.no_grad():
                results = model(frame, conf=MIN_CONF, verbose=False, imgsz=224)

            dets = []
            if len(results) > 0 and getattr(results[0], "boxes", None) is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()

                for i, (x1, y1, x2, y2) in enumerate(boxes):
                    w = float(x2 - x1)
                    h = float(y2 - y1)
                    conf = float(confs[i])

                    if conf < MIN_CONF:
                        continue

                    dets.append(([float(x1), float(y1), w, h], conf, "face"))

            with lock:
                last_detections = dets
                detector_ready = True

        except Exception as e:
            print(f"[Detector error] {e}")
            with lock:
                last_detections = []
                detector_ready = True


thread = threading.Thread(target=detector_thread, daemon=True)
thread.start()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

target_fps = 25
frame_time = 1.0 / target_fps
fps_buffer = []
frame_skip = 1
frame_counter = 0

print(f"Target FPS: {target_fps}")

while True:
    loop_start = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    frame_counter += 1

    with lock:
        if frame_for_detector is None and detector_ready and frame_counter % frame_skip == 0:

            frame_for_detector = frame.copy()

    with lock:
        detections = deepcopy(last_detections)

    if len(detections) > 0:
        try:
            tracks = tracker.update_tracks(detections, frame=frame)
        except Exception as e:
            print(f"[Tracker update error] {e}")
            tracker = DeepSort(
                max_age=10, n_init=2, max_cosine_distance=0.4,
                embedder="mobilenet", half=False, max_iou_distance=0.7,
                nn_budget=100
            )
            tracks = []

        active_tracks_count = sum(1 for t in tracker.tracker.tracks if t.is_confirmed())
        if active_tracks_count > 300:
            print("[Warning] Too many active tracks: reinitializing tracker")
            tracker = DeepSort(
                max_age=10, n_init=2, max_cosine_distance=0.4,
                embedder="mobilenet", half=False, max_iou_distance=0.7,
                nn_budget=100
            )
            tracks = []

        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID {t.track_id}", (x1, max(0, y1 - 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    current_fps = 1.0 / (time.time() - loop_start + 1e-6)
    fps_buffer.append(current_fps)
    if len(fps_buffer) > 10:
        fps_buffer.pop(0)

    fps = np.mean(fps_buffer)

    if fps < 20:
        frame_skip = min(frame_skip + 1, 4)
    elif fps > 30:
        frame_skip = max(frame_skip - 1, 1)

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Detections: {len(detections)}", (10, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.putText(frame, f"Skip: {frame_skip}", (10, 90),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Fast Face Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

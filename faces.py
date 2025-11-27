import cv2
import time
import threading
import torch
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


model_path = r"runs\detect\wider_face_yolov8n\weights\best.pt"

model = YOLO(model_path)
if torch.cuda.is_available():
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
)

last_detections = []
frame_for_detector = None
detector_ready = True
lock = threading.Lock()

def detector_thread():
    global frame_for_detector, last_detections, detector_ready
    
    while True:
        if frame_for_detector is None:
            time.sleep(0.001)
            continue

        lock.acquire()
        frame = frame_for_detector.copy()
        frame_for_detector = None
        detector_ready = False
        lock.release()

        try:
            results = model(frame, conf=0.4, verbose=False, imgsz=224)  # Зменшений розмір
            
            dets = []
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                
                for i, (x1, y1, x2, y2) in enumerate(boxes):
                    w = x2 - x1
                    h = y2 - y1
                    dets.append(([x1, y1, w, h], float(confs[i]), "face"))
            
            lock.acquire()
            last_detections = dets
            detector_ready = True
            lock.release()
            
        except Exception as e:
            print(f"Detection error: {e}")
            lock.acquire()
            last_detections = []
            detector_ready = True
            lock.release()


thread = threading.Thread(target=detector_thread, daemon=True)
thread.start()


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)  # Баланс якості та швидкості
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
    
    lock.acquire()
    if frame_for_detector is None and detector_ready and frame_counter % frame_skip == 0:
        frame_for_detector = frame.copy()
    lock.release()

    lock.acquire()
    detections = last_detections.copy()
    lock.release()

    if len(detections) > 0:
        tracks = tracker.update_tracks(detections, frame=frame)
        
        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID {t.track_id}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    current_fps = 1.0 / (time.time() - loop_start)
    fps_buffer.append(current_fps)
    if len(fps_buffer) > 10:
        fps_buffer.pop(0)
    
    fps = np.mean(fps_buffer)

    if fps < 20:
        frame_skip = min(frame_skip + 1, 3)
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
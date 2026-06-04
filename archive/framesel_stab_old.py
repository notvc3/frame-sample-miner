import cv2
import os
import sys
import numpy as np
from ultralytics import YOLO
import json
import time

# ---- КОЭФФИЦИЕНТЫ / НАСТРОЙКИ ----
TARGET_FPS = 1.0
MIN_INTERVAL_SEC = 0.5
VISIBILITY_THRESHOLD = 0.5
OUTPUT_DIR = "selected_frames"

# ---- ОПТИМИЗАЦИИ ----
PROCESS_EVERY_N = 1
INFERENCE_SIZE = (1280, 720)

# ---- КОМПЕНСАЦИЯ ДВИЖЕНИЯ КАМЕРЫ ----
ORB_FEATURES = 300
RANSAC_THRESHOLD = 5.0
MIN_MATCHES = 10

model = YOLO("yolov8n-pose.pt")

if len(sys.argv) < 2:
    print("Использование: python framesel_stab.py <путь_к_видео>")
    sys.exit(1)

video_path = sys.argv[1]
base_name = os.path.splitext(video_path)[0]
OUTPUT_DIR = os.path.join(base_name, "selected_frames")

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
min_interval_frames = int(MIN_INTERVAL_SEC * fps)

frame_count = 0
prev_landmarks = {}

total_scores = {}
vis_scores = {}
move_scores = {}
trackint_scores = {}
head_scores = {}

NOSE_IDX = 0
LWRIST_IDX = 9
RWRIST_IDX = 10

orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
prev_des = None
prev_kp = None
h, w = None, None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    if frame_count % PROCESS_EVERY_N != 0:
        frame_count += 1
        continue

    if frame_count % 10 == 0:
        print(f"\rОбработка кадра {frame_count} / {total_frames}", end="", flush=True)
        # time.sleep(1)

    if h is None:
        h, w = frame.shape[:2]

    frame_small = cv2.resize(frame, INFERENCE_SIZE)
    sw, sh = INFERENCE_SIZE
    results = model.track(frame_small, persist=True, verbose=False)

    vis_score = 0.0
    move_score = 0.0
    head_score = 0.0
    track_score = 0.0
    n_people = 0
    curr_tracks = {}
    H_inv = None

    # ---- ВЫЧИСЛЕНИЕ ГОМОГРАФИИ (компенсация движения камеры) ----
    mask_roi = np.ones(frame_small.shape[:2], dtype=np.uint8) * 255
    for r in results:
        if r.boxes is not None and r.boxes.xyxy is not None:
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(mask_roi, (x1, y1), (x2, y2), 0, -1)

    kp_curr, des_curr = orb.detectAndCompute(frame_small, mask_roi)

    if prev_des is not None and des_curr is not None and len(des_curr) > 0:
        matches = bf.match(prev_des, des_curr)
        matches = sorted(matches, key=lambda x: x.distance)
        if len(matches) >= MIN_MATCHES:
            src_pts = np.float32([prev_kp[m.queryIdx].pt for m in matches])
            dst_pts = np.float32([kp_curr[m.trainIdx].pt for m in matches])
            H, mask_h = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, RANSAC_THRESHOLD)
            if H is not None:
                H_inv = H

    prev_kp = kp_curr
    prev_des = des_curr

    # ---- ОБРАБОТКА КЛЮЧЕВЫХ ТОЧЕК ----
    for r in results:
        if r.keypoints is None or r.boxes is None or r.boxes.id is None:
            continue
        kpts = r.keypoints.xy.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int)
        n_people = kpts.shape[0]
        if n_people == 0:
            continue
        for i in range(n_people):
            tid = ids[i]
            person_raw = kpts[i]

            # Нормализация в [0..1] относительно размеров кадра
            person_raw_norm = (person_raw / [sw, sh]).astype(np.float32)

            # Компенсация движения камеры: маппим текущие точки в систему координат предыдущего кадра
            if H_inv is not None:
                person_px = person_raw.reshape(1, -1, 2)
                person_stab = cv2.perspectiveTransform(person_px, H_inv)
                person_stab_norm = (person_stab.reshape(-1, 2) / [sw, sh]).astype(np.float32)
            else:
                person_stab_norm = person_raw_norm

            curr_tracks[tid] = person_stab_norm

            # Критерий: visibility / occlusion
            if r.keypoints.conf is not None:
                confs = r.keypoints.conf.cpu().numpy()[i]
                for conf in confs:
                    if conf < VISIBILITY_THRESHOLD:
                        vis_score += (VISIBILITY_THRESHOLD - float(conf)) * 2.0

            # Критерий: движение для каждого трека (в нормализованных координатах)
            if tid in prev_landmarks:
                move_score += float(np.mean(np.linalg.norm(person_stab_norm - prev_landmarks[tid], axis=1))) * 1000

            # Храним нормализованные координаты для сравнения на следующем кадре
            prev_landmarks[tid] = person_raw_norm

    head_scores[frame_count] = head_score
    vis_scores[frame_count] = vis_score
    move_scores[frame_count] = move_score
    trackint_scores[frame_count] = track_score

    frame_count += 1

# ---- НОРМАЛИЗАЦИЯ SCORE ----
vis_min = min(vis_scores.values())
vis_max = max(vis_scores.values())
vis_range = vis_max - vis_min or 1

move_min = min(move_scores.values())
move_max = max(move_scores.values())
move_range = move_max - move_min or 1

for idx in vis_scores:
    vis_norm = (vis_scores[idx] - vis_min) / vis_range * 100
    move_norm = (move_scores[idx] - move_min) / move_range * 100
    total_scores[idx] = vis_norm + move_norm

# ---- ОТБОР КАДРОВ ----
print(f"\nОтбор кадров")
target_count = int((frame_count / fps) * TARGET_FPS)
step = (max(total_scores.values()) - min(total_scores.values())) / 1000
threshold = min(total_scores.values()) + step

while True:
    current_count = 0
    last_selected = -min_interval_frames - 1
    for idx in range(frame_count):
        if idx not in total_scores:
            continue
        if total_scores[idx] > threshold and (idx - last_selected) >= min_interval_frames:
            current_count += 1
            last_selected = idx
    if current_count < target_count:
        break
    threshold += step

# ---- СОХРАНЕНИЕ КАДРОВ ----
print(f"Сохранение")
os.makedirs(OUTPUT_DIR, exist_ok=True)
last_selected = -min_interval_frames - 1
saved_indices = []
for idx in range(frame_count):
    if idx not in total_scores:
        continue
    score = total_scores[idx]
    if score > threshold and (idx - last_selected) >= min_interval_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            path = os.path.join(OUTPUT_DIR, f"frame_{idx:06d}.jpg")
            cv2.imwrite(path, frame)
            saved_indices.append(idx)
        last_selected = idx
cap.release()

# ---- СОХРАНЕНИЕ JSON ----
os.makedirs(base_name, exist_ok=True)
with open(os.path.join(base_name, "selected_frames.json"), "w", encoding="utf-8") as f:
    json.dump(saved_indices, f, ensure_ascii=False, indent=2)
with open(os.path.join(base_name, "vis_scores.json"), "w", encoding="utf-8") as f:
    json.dump(vis_scores, f, ensure_ascii=False, indent=2)
with open(os.path.join(base_name, "move_scores.json"), "w", encoding="utf-8") as f:
    json.dump(move_scores, f, ensure_ascii=False, indent=2)
with open(os.path.join(base_name, "total_scores.json"), "w", encoding="utf-8") as f:
    json.dump(total_scores, f, ensure_ascii=False, indent=2)

print(f"Отобрано кадров: {len(saved_indices)} / {frame_count}")

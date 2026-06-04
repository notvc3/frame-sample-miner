import cv2
import os
import numpy as np
from ultralytics import YOLO
import json

# ---- КОЭФФИЦИЕНТЫ / НАСТРОЙКИ ----
MIN_INTERVAL_SEC = 0.5      # минимальный интервал между отобранными кадрами (dedup)
TARGET_FPS = 1.0            # жклаемое кол-во отобранных кадров
VISIBILITY_THRESHOLD = 0.5  # перекрытие (низкий conf keypoints)
MOVEMENT_THRESHOLD = 0.08   # изменение позы между кадрами
# TRACK_INTERSECT_DIST = 0.05 # относит. дистанция (0..1) для "пересечения треков"
OUTPUT_DIR = "selected_frames"

model = YOLO("yolov8n-pose.pt")

cap = cv2.VideoCapture('vids/dig3.mp4')
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
#print(f"FPS: {fps}")
min_interval_frames = int(MIN_INTERVAL_SEC * fps)

frame_count = 0
prev_landmarks = {}
track_history = {}

vis_scores = {}
move_scores = {}
trackint_scores = {}
head_scores = {}
total_scores = {}

NOSE_IDX = 0
LWRIST_IDX = 9
RWRIST_IDX = 10

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    if frame_count % 100 == 0:
        print(f"Обработка кадра {frame_count}")

    # Используем трекинг
    results = model.track(frame, persist=True, verbose=False)

    score = 0.0
    vis_score = 0.0
    head_score = 0.0
    move_score = 0.0
    track_score = 0.0
    n_people = 0
    curr_tracks = {}

    for r in results:
        if r.keypoints is None or r.boxes is None or r.boxes.id is None:
            continue
        kpts = r.keypoints.xy.cpu().numpy()  # [num_people, 17, 2]
        ids = r.boxes.id.cpu().numpy().astype(int)  # [num_people]
        n_people = kpts.shape[0]
        if n_people == 0:
            continue
        for i in range(n_people):
            tid = ids[i]
            person = kpts[i]
            curr_tracks[tid] = person
            # Критерий 2: visibility / occlusion
            if r.keypoints.conf is not None:
                confs = r.keypoints.conf.cpu().numpy()[i]
                for conf in confs:
                    if conf < VISIBILITY_THRESHOLD:
                        vis_score += (VISIBILITY_THRESHOLD - float(conf)) * 2.0
            # Критерий 4: движение головы/рук
            # head_wrist = person[[NOSE_IDX, LWRIST_IDX, RWRIST_IDX], :]
            # head_wrist_flow = float(np.sum(np.abs(head_wrist - 0.5)))
            # if head_wrist_flow > 5350:
            #     head_score += head_wrist_flow * 0.001
            # Критерий 3: движение для каждого трека
            if tid in prev_landmarks:
                diff = float(np.mean(np.linalg.norm(person - prev_landmarks[tid], axis=1)))
                if diff > MOVEMENT_THRESHOLD:
                    move_score += diff / 2
            prev_landmarks[tid] = person
    score += vis_score
    #score += head_score
    score += move_score
    head_scores[frame_count] = head_score
    vis_scores[frame_count] = vis_score
    move_scores[frame_count] = move_score

    # Критерий 1: пересечение треков
    # track_ids = list(curr_tracks.keys())
    # for i in range(len(track_ids)):
    #     for j in range(i+1, len(track_ids)):
    #         p1 = curr_tracks[track_ids[i]][NOSE_IDX]  # точка "нос" каждого трека
    #         p2 = curr_tracks[track_ids[j]][NOSE_IDX]
    #         dist = np.linalg.norm(p1 - p2)
    #         if dist < TRACK_INTERSECT_DIST:
    #             track_score += 1 - dist
    #score += track_score
    trackint_scores[frame_count] = track_score
    # Сохраняем историю треков (можно расширить для анализа траекторий)
    track_history[frame_count] = curr_tracks

    total_scores[frame_count] = score
    frame_count += 1

# ---- ОТБОР КАДРОВ (после обработки всех кадров) ----
target_count = (frame_count / fps ) * TARGET_FPS
step = (max(total_scores.values()) - min(total_scores.values())) / 1000
threshold = min(total_scores.values()) + step
current_count = frame_count

while current_count > target_count:
    current_count = 0
    last_selected = -min_interval_frames - 1
    for idx in range(frame_count):
        if idx not in total_scores:
            continue
        score = total_scores[idx]
        if score > threshold and (idx - last_selected) >= min_interval_frames:
            current_count += 1
            last_selected = idx
    if current_count < target_count:
        break
    threshold += step

# ---- СОХРАНЕНИЕ ----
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

with open("chosen_frames.json", "w", encoding="utf-8") as f:
    json.dump(saved_indices, f, ensure_ascii=False, indent=2)

# ---- СОХРАНЕНИЕ JSON ----
with open("vis_scores.json", "w", encoding="utf-8") as f:
    json.dump(vis_scores, f, ensure_ascii=False, indent=2)
with open("move_scores.json", "w", encoding="utf-8") as f:
    json.dump(move_scores, f, ensure_ascii=False, indent=2)
with open("trackint_scores.json", "w", encoding="utf-8") as f:
    json.dump(trackint_scores, f, ensure_ascii=False, indent=2)
with open("head_scores.json", "w", encoding="utf-8") as f:
    json.dump(head_scores, f, ensure_ascii=False, indent=2)
with open("total_scores.json", "w", encoding="utf-8") as f:
    json.dump(total_scores, f, ensure_ascii=False, indent=2)

print(f"Отобрано кадров: {len(saved_indices)} / {frame_count}")
print(f"Сохранено в: {OUTPUT_DIR}/")

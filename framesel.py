"""
Отбор ключевых кадров из видео с компенсацией движения камеры.

Критерии: visibility (перекрытие точек) + movement (изменение позы).
"""

import argparse
import logging
import os
import sys
import json
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.engine.results import Results

logger = logging.getLogger("framesel")


@dataclass
class Config:
    target_fps: float = 1.0
    min_interval_sec: float = 0.5
    visibility_threshold: float = 0.5
    process_every_n: int = 1
    inference_size: tuple[int, int] = (1280, 720)
    orb_features: int = 300
    ransac_threshold: float = 5.0
    min_matches: int = 10


def load_config(path: str = "config.yaml") -> Config:
    """Загружает настройки из YAML-файла. Если файла нет — возвращает Config по умолчанию."""
    if not os.path.exists(path):
        return Config()
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config(
        target_fps=float(raw.get("target_fps", 1.0)),
        min_interval_sec=float(raw.get("min_interval_sec", 0.5)),
        visibility_threshold=float(raw.get("visibility_threshold", 0.5)),
        process_every_n=int(raw.get("process_every_n", 1)),
        inference_size=tuple(raw.get("inference_size", (1280, 720))),
        orb_features=int(raw.get("orb_features", 300)),
        ransac_threshold=float(raw.get("ransac_threshold", 5.0)),
        min_matches=int(raw.get("min_matches", 10)),
    )


def compute_homography(
    frame_small: np.ndarray,
    results: list[Results],
    orb: cv2.ORB,
    bf: cv2.BFMatcher,
    prev_kp: Optional[tuple],
    prev_des: Optional[np.ndarray],
    cfg: Config,
) -> tuple[Optional[np.ndarray], tuple, Optional[np.ndarray]]:
    """Вычисляет гомографию текущего кадра → предыдущий (компенсация движения камеры)."""
    mask_roi = np.ones(frame_small.shape[:2], dtype=np.uint8) * 255
    for r in results:
        if r.boxes is not None and r.boxes.xyxy is not None:
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(mask_roi, (x1, y1), (x2, y2), 0, -1)

    kp_curr, des_curr = orb.detectAndCompute(frame_small, mask_roi)

    H_inv = None
    if prev_des is not None and des_curr is not None and len(des_curr) > 0:
        matches = bf.match(prev_des, des_curr)
        matches = sorted(matches, key=lambda x: x.distance)
        if len(matches) >= cfg.min_matches:
            src_pts = np.float32([prev_kp[m.queryIdx].pt for m in matches])
            dst_pts = np.float32([kp_curr[m.trainIdx].pt for m in matches])
            H, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, cfg.ransac_threshold)
            if H is not None:
                H_inv = H

    return H_inv, kp_curr, des_curr


def score_frame(
    results: list[Results],
    H_inv: Optional[np.ndarray],
    sw: int,
    sh: int,
    prev_landmarks: dict[int, np.ndarray],
    cfg: Config,
) -> tuple[float, float, dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Вычисляет vis_score и move_score для одного кадра."""
    vis_score = 0.0
    move_score = 0.0
    curr_tracks: dict[int, np.ndarray] = {}
    new_landmarks: dict[int, np.ndarray] = {}

    for r in results:
        if r.keypoints is None or r.boxes is None or r.boxes.id is None:
            continue
        kpts = r.keypoints.xy.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int)
        if kpts.shape[0] == 0:
            continue

        for i in range(kpts.shape[0]):
            tid = ids[i]
            person_raw = kpts[i]
            person_raw_norm = (person_raw / [sw, sh]).astype(np.float32)

            if H_inv is not None:
                person_px = person_raw.reshape(1, -1, 2)
                person_stab = cv2.perspectiveTransform(person_px, H_inv)
                person_stab_norm = (person_stab.reshape(-1, 2) / [sw, sh]).astype(np.float32)
            else:
                person_stab_norm = person_raw_norm

            curr_tracks[tid] = person_stab_norm

            if r.keypoints.conf is not None:
                confs = r.keypoints.conf.cpu().numpy()[i]
                for conf in confs:
                    if conf < cfg.visibility_threshold:
                        vis_score += (cfg.visibility_threshold - float(conf)) * 2.0

            if tid in prev_landmarks:
                diff = np.mean(np.linalg.norm(person_stab_norm - prev_landmarks[tid], axis=1))
                move_score += float(diff) * 1000

            new_landmarks[tid] = person_raw_norm

    return vis_score, move_score, curr_tracks, new_landmarks


def normalize_scores(
    vis_scores: dict[int, float],
    move_scores: dict[int, float],
) -> dict[int, float]:
    """Нормализует vis и move scores в диапазон [0, 100] и возвращает total = vis + move."""
    vis_min, vis_max = min(vis_scores.values()), max(vis_scores.values())
    vis_range = vis_max - vis_min or 1

    move_min, move_max = min(move_scores.values()), max(move_scores.values())
    move_range = move_max - move_min or 1

    total_scores = {}
    for idx in vis_scores:
        vis_norm = (vis_scores[idx] - vis_min) / vis_range * 100
        move_norm = (move_scores[idx] - move_min) / move_range * 100
        total_scores[idx] = vis_norm + move_norm

    return total_scores


def select_frames(
    total_scores: dict[int, float],
    frame_count: int,
    fps: float,
    min_interval_frames: int,
    target_fps: float,
) -> float:
    """Подбирает порог, чтобы отобрать ~target_fps кадров/сек с учетом min интервала."""
    target_count = max(int((len(total_scores) / fps) * target_fps), 1)
    score_min = min(total_scores.values())
    score_max = max(total_scores.values())
    step = (score_max - score_min) / 1000
    threshold = score_min + step

    for _ in range(2000):
        current_count = 0
        last_selected = -min_interval_frames - 1
        for idx in range(frame_count):
            if idx not in total_scores:
                continue
            if total_scores[idx] > threshold and (idx - last_selected) >= min_interval_frames:
                current_count += 1
                last_selected = idx
        if current_count < target_count:
            return threshold
        threshold += step

    raise RuntimeError(
        f"Не удалось подобрать порог за 2000 итераций "
        f"(target={target_count}, range=[{score_min:.1f}, {score_max:.1f}])"
    )


def save_frames(
    cap: cv2.VideoCapture,
    total_scores: dict[int, float],
    threshold: float,
    output_dir: str,
    min_interval_frames: int,
) -> list[int]:
    """Сохраняет кадры, прошедшие порог, в output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    last_selected = -min_interval_frames - 1
    saved = []

    for idx in sorted(total_scores):
        if total_scores[idx] <= threshold:
            continue
        if idx - last_selected < min_interval_frames:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            path = os.path.join(output_dir, f"frame_{idx:06d}.jpg")
            cv2.imwrite(path, frame)
            saved.append(idx)
        last_selected = idx

    return saved


def save_json(
    base_dir: str,
    saved_indices: list[int],
    vis_scores: dict[int, float],
    move_scores: dict[int, float],
    total_scores: dict[int, float],
) -> None:
    """Сохраняет все результаты в JSON-файлы внутри base_dir."""
    os.makedirs(base_dir, exist_ok=True)

    files = {
        "selected_frames.json": saved_indices,
        "vis_scores.json": vis_scores,
        "move_scores.json": move_scores,
        "total_scores.json": total_scores,
    }
    for filename, data in files.items():
        with open(os.path.join(base_dir, filename), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


def process_video(video_path: str, model: YOLO, cfg: Config) -> None:
    """Обрабатывает одно видео: читает кадры, считает scores, отбирает и сохраняет."""
    if not os.path.exists(video_path):
        logger.error("Файл не найден: %s", video_path)
        sys.exit(1)

    base_name = os.path.splitext(video_path)[0]
    output_dir = os.path.join(base_name, "selected_frames")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("Не удалось открыть видео: %s", video_path)
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        logger.error("Видео не содержит кадров: %s", video_path)
        sys.exit(1)
    min_interval_frames = int(cfg.min_interval_sec * fps)

    orb = cv2.ORB_create(nfeatures=cfg.orb_features)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    prev_kp, prev_des = None, None
    prev_landmarks: dict[int, np.ndarray] = {}
    vis_scores: dict[int, float] = {}
    move_scores: dict[int, float] = {}
    sw, sh = cfg.inference_size

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % cfg.process_every_n != 0:
            frame_count += 1
            continue

        if frame_count % 10 == 0:
            logger.info("\rОбработка кадра %d / %d", frame_count, total_frames)

        frame_small = cv2.resize(frame, cfg.inference_size)
        results = model.track(frame_small, persist=True, verbose=False)

        H_inv, prev_kp, prev_des = compute_homography(
            frame_small, results, orb, bf, prev_kp, prev_des, cfg
        )
        vis_score, move_score, _, new_landmarks = score_frame(
            results, H_inv, sw, sh, prev_landmarks, cfg
        )
        prev_landmarks.update(new_landmarks)

        vis_scores[frame_count] = vis_score
        move_scores[frame_count] = move_score
        frame_count += 1

    total_scores = normalize_scores(vis_scores, move_scores)

    if not total_scores:
        logger.error("Не удалось обработать ни одного кадра (YOLO не нашёл людей?)")
        sys.exit(1)

    logger.info("Отбор кадров")
    threshold = select_frames(
        total_scores, frame_count, fps, min_interval_frames, cfg.target_fps
    )

    logger.info("Сохранение")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    saved_indices = save_frames(cap, total_scores, threshold, output_dir, min_interval_frames)
    cap.release()

    save_json(base_name, saved_indices, vis_scores, move_scores, total_scores)

    logger.info("Отобрано кадров: %d / %d", len(saved_indices), frame_count)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()

    parser = argparse.ArgumentParser(
        description="Отбор ключевых кадров из видео с компенсацией движения камеры"
    )
    parser.add_argument("video", help="путь к видеофайлу")
    parser.add_argument("--target-fps", type=float, default=cfg.target_fps,
                        help=f"целевая частота кадров (default: {cfg.target_fps})")
    parser.add_argument("--min-interval", type=float, default=cfg.min_interval_sec,
                        help=f"минимальный интервал между кадрами в секундах (default: {cfg.min_interval_sec})")
    parser.add_argument("--process-every", type=int, default=cfg.process_every_n,
                        help=f"обрабатывать каждый N-й кадр (default: {cfg.process_every_n})")
    parser.add_argument("--orb-features", type=int, default=cfg.orb_features,
                        help=f"число ORB-фич (default: {cfg.orb_features})")
    args = parser.parse_args()

    cfg.target_fps = args.target_fps
    cfg.min_interval_sec = args.min_interval
    cfg.process_every_n = args.process_every
    cfg.orb_features = args.orb_features

    model = YOLO("yolov8n-pose.pt")
    process_video(args.video, model, cfg)

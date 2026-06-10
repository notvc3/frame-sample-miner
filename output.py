"""Запись результатов: кадры (видео/папка), JSON-оценки и манифест запуска.

save_frames_at/save_image_frames — кадры; save_json — оценки по кадрам; file_sha256 +
_library_versions + write_run_manifest — run_info.json для воспроизводимости.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from typing import TYPE_CHECKING

import cv2
import numpy as np

from selection import selected_indices

if TYPE_CHECKING:
    from framesel import Config


def file_sha256(path: str) -> str | None:
    """SHA-256 файла (или None, если файла нет). Нужен для версионирования артефактов."""
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _library_versions() -> dict[str, str]:
    """Версии ключевых библиотек — для записи в run_info.json (воспроизводимость)."""
    versions = {"opencv": cv2.__version__, "numpy": np.__version__}
    for name in ("ultralytics", "torch"):
        try:
            module = __import__(name)
            versions[name] = module.__version__
        except Exception:  # noqa: BLE001 — библиотеки опциональны
            pass
    return versions


def save_frames_at(
    cap: cv2.VideoCapture,
    wanted: list[int],
    output_dir: str,
) -> list[int]:
    """Сохраняет кадры с указанными индексами в output_dir.

    Читает видео последовательно до последнего нужного кадра (без медленного
    случайного seek) и сохраняет только попавшие в список. Общий путь сохранения
    для обоих режимов отбора: threshold передаёт сюда selected_indices, diversity —
    результат select_diverse.
    """
    os.makedirs(output_dir, exist_ok=True)
    if not wanted:
        return []

    wanted_set = set(wanted)
    max_idx = max(wanted)
    saved: list[int] = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    idx = 0
    while idx <= max_idx:
        ret, frame = cap.read()
        if not ret:
            break
        if idx in wanted_set:
            path = os.path.join(output_dir, f"frame_{idx:06d}.jpg")
            cv2.imwrite(path, frame)
            saved.append(idx)
        idx += 1

    return saved


def save_frames(
    cap: cv2.VideoCapture,
    total_scores: dict[int, float],
    threshold: float,
    output_dir: str,
    min_interval_frames: int,
) -> list[int]:
    """Отбирает кадры по порогу (selected_indices) и сохраняет их (save_frames_at)."""
    wanted = selected_indices(total_scores, threshold, min_interval_frames)
    return save_frames_at(cap, wanted, output_dir)


def save_image_frames(files: list[str], wanted: list[int], output_dir: str) -> list[int]:
    """Копирует отобранные исходные картинки (по индексам) в output_dir.

    Для входа «папка картинок»: исходники уже файлы, поэтому копируем их, а не
    перекодируем (без потери качества). Имя нормализуем в frame_<idx>.<ext>.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved: list[int] = []
    for idx in sorted(wanted):
        src = files[idx]
        ext = os.path.splitext(src)[1] or ".jpg"
        shutil.copy2(src, os.path.join(output_dir, f"frame_{idx:06d}{ext}"))
        saved.append(idx)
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


def write_run_manifest(
    base_dir: str,
    video_path: str,
    cfg: Config,
    fps: float | None,
    total_frames: int,
    frames_processed: int,
    total_scores: dict[int, float],
    threshold: float | None,
    saved_indices: list[int],
    elapsed_sec: float,
    started_at: str,
) -> None:
    """Пишет run_info.json — лёгкий трекинг эксперимента без внешних зависимостей.

    Фиксирует параметры запуска, версии библиотек, хеш модели и метрики, чтобы
    запуск можно было воспроизвести и сравнить с другими.
    """
    os.makedirs(base_dir, exist_ok=True)
    scores = list(total_scores.values())
    manifest = {
        "started_at": started_at,
        "elapsed_sec": round(elapsed_sec, 2),
        "video": {
            "path": video_path,
            "size_bytes": os.path.getsize(video_path) if os.path.isfile(video_path) else None,
            "fps": fps,
            "total_frames": total_frames,
        },
        "model": {
            "path": cfg.model_path,
            "sha256": file_sha256(cfg.model_path),
        },
        "config": asdict(cfg),
        "library_versions": _library_versions(),
        "metrics": {
            "frames_processed": frames_processed,
            "frames_selected": len(saved_indices),
            "threshold": threshold,
            "score_min": min(scores) if scores else None,
            "score_max": max(scores) if scores else None,
            "score_mean": float(np.mean(scores)) if scores else None,
        },
    }
    with open(os.path.join(base_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

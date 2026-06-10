"""Фото-вход: отбор кадров из папки картинок (например «первый кадр каждой секунды»).

У набора картинок нет оси времени, поэтому параметры покадровые (frames_keep,
frames_min_gap), а move-метрика — только форма позы (перемещение/камера между
дискретными кадрами неприменимы). Видео-вход — в video.py.
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import cv2
import numpy as np

from framesel import (
    IMAGE_EXTS,
    Config,
    VideoProcessingError,
    add_settings_args,
    apply_settings_args,
    load_config,
    resolve_select_mode,
    set_seed,
)
from output import save_image_frames, save_json, write_run_manifest
from scoring import score_frame_move
from selection import (
    frames_target_count,
    normalize_scores,
    select_diverse,
    select_threshold,
    selected_indices,
)

if TYPE_CHECKING:
    from ultralytics import YOLO

logger = logging.getLogger("photos")


def process_frames_dir(frames_dir: str, model: YOLO, cfg: Config) -> None:
    """Обрабатывает папку картинок (например «первый кадр каждой секунды» из видео).

    Кадры — дискретный набор без оси времени, поэтому никакого fps: число кадров
    задаётся покадрово (frames_keep — доля или абсолютное число), зазор — frames_min_gap
    в кадрах. Перемещение и компенсация камеры между дискретными кадрами неприменимы,
    поэтому move-метрика идёт только по форме позы (include_translation=False). Режим
    выбирает resolve_select_mode: по умолчанию кадры считаются упорядоченными
    (threshold по форме), флаг unrelated → diversity.
    """
    if not os.path.isdir(frames_dir):
        raise VideoProcessingError(f"Папка не найдена: {frames_dir}")

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    files = sorted(
        p for p in glob.glob(os.path.join(frames_dir, "*")) if p.lower().endswith(IMAGE_EXTS)
    )
    if not files:
        raise VideoProcessingError(f"В папке нет картинок ({', '.join(IMAGE_EXTS)}): {frames_dir}")

    base_name = frames_dir.rstrip("/\\") + "_selected"
    output_dir = os.path.join(base_name, "selected_frames")

    total_frames = len(files)

    effective_select = resolve_select_mode(
        cfg.select_mode, is_frames_dir=True, unrelated=cfg.unrelated
    )
    diversity = effective_select == "diversity"

    # Зазор между отобранными измеряется в индексах кадров и осмыслен только для
    # упорядоченного набора. У несвязанных кадров (--unrelated) порядок ничего не
    # значит, поэтому зазор там не применяется.
    min_gap = cfg.frames_min_gap
    if cfg.unrelated and min_gap > 0:
        logger.warning(
            "--frames-min-gap=%d игнорируется для --unrelated: "
            "у несвязанных кадров порядок не имеет физического смысла",
            min_gap,
        )
        min_gap = 0

    logger.info(
        "Папка картинок: %d кадров, режим отбора=%s, min_gap=%d кадр.",
        total_frames,
        effective_select,
        min_gap,
    )

    prev_boxes: list[np.ndarray] = []
    prev_poses: list[np.ndarray] = []
    prev_centroids: list[np.ndarray] = []
    vis_scores: dict[int, float] = {}
    move_scores: dict[int, float] = {}
    frame_poses: dict[int, list[np.ndarray]] = {}

    for idx, path in enumerate(files):
        frame = cv2.imread(path)
        if frame is None:
            logger.warning("Пропуск нечитаемой картинки: %s", path)
            continue
        if idx % 10 == 0:
            logger.info("Обработка кадра %d / %d", idx, total_frames)

        # imgsz YOLO (h, w) — реальное разрешение инференса, без cv2.resize
        results = model.predict(
            frame, imgsz=(cfg.inference_size[1], cfg.inference_size[0]), verbose=False
        )
        # Фото: перемещение и компенсация камеры между дискретными кадрами неприменимы →
        # include_translation=False — остаётся только форма позы.
        if diversity:
            vis_score, _move, _b, curr_poses, _c = score_frame_move(
                results, None, [], [], [], None, cfg, include_translation=False
            )
            vis_scores[idx] = vis_score
            frame_poses[idx] = curr_poses
        else:  # threshold по форме позы
            vis_score, move_score, prev_boxes, prev_poses, prev_centroids = score_frame_move(
                results,
                None,
                prev_boxes,
                prev_poses,
                prev_centroids,
                None,
                cfg,
                include_translation=False,
            )
            vis_scores[idx] = vis_score
            move_scores[idx] = move_score

    if not vis_scores:
        raise VideoProcessingError("Не удалось обработать ни одного кадра (YOLO не нашёл людей?)")

    target_count = frames_target_count(len(vis_scores), cfg.frames_keep)
    if diversity:
        logger.info("Отбор по разнообразию: цель ~%d из %d", target_count, len(vis_scores))
        wanted = select_diverse(frame_poses, vis_scores, target_count, min_gap, cfg)
        total_scores = dict(vis_scores)
        threshold = None
    else:
        total_scores = normalize_scores(vis_scores, move_scores, cfg.vis_weight, cfg.move_weight)
        logger.info("Отбор кадров (threshold): цель ~%d из %d", target_count, len(vis_scores))
        threshold = select_threshold(total_scores, target_count, min_gap)
        wanted = selected_indices(total_scores, threshold, min_gap)

    if not cfg.save_outputs:
        return

    logger.info("Сохранение")
    saved_indices = save_image_frames(files, wanted, output_dir)
    save_json(base_name, saved_indices, vis_scores, move_scores, total_scores)
    write_run_manifest(
        base_name,
        frames_dir,
        cfg,
        None,
        total_frames,
        len(vis_scores),
        total_scores,
        threshold,
        saved_indices,
        time.perf_counter() - t0,
        started_at,
    )
    logger.info("Отобрано кадров: %d / %d обработано", len(saved_indices), len(vis_scores))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    parser = argparse.ArgumentParser(description="Фото-вход: отбор кадров из папки картинок")
    parser.add_argument("source", help="папка с картинками (.jpg/.png/...)")
    add_settings_args(parser, cfg)
    args = parser.parse_args()

    try:
        apply_settings_args(cfg, args)
    except ValueError as exc:
        parser.error(str(exc))
    set_seed(cfg.seed)

    from ultralytics import YOLO

    model = YOLO(cfg.model_path)
    try:
        process_frames_dir(args.source, model, cfg)
    except VideoProcessingError as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()

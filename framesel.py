"""Ядро Frame Sample Miner: общая библиотека входов, без собственного CLI/__main__.

Точки входа-скрипты — video.py (видео/батч/группы) и photos.py (папка картинок);
этот модуль они импортируют. Здесь: Config + load_config, валидаторы и resolve_*
(model_path/select_mode), общий CLI-парсер (add_settings_args/apply_settings_args)
и process_video — обработка одного видео (критерии: visibility = перекрытие точек,
movement = move-метрика из scoring). Отбор — в selection, запись — в output.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import cv2
import numpy as np
import yaml

from output import save_frames_at, save_json, write_run_manifest
from scoring import score_frame_move
from selection import (
    normalize_scores,
    select_diverse,
    select_frames,
    selected_indices,
)

# Тяжёлые ML-зависимости (torch/ultralytics) импортируются лениво — внутри
# process_video и точек входа (video.py/photos.py). Благодаря этому модуль можно
# импортировать для unit-тестов чистой логики без установки torch (важно для CI).
if TYPE_CHECKING:
    from ultralytics import YOLO

logger = logging.getLogger("framesel")

# Веса по умолчанию выбираются под железо (model_path: auto):
# CPU — лёгкая yolo26n-pose (быстрый инференс на ядрах);
# GPU — точная yolo26m-pose (на GPU дороже n всего в ~2.8× по времени кадра,
# но заметно выше mAP поз; на CPU была бы в ~5× медленнее, потому там n).
MODEL_CPU = "yolo26n-pose.pt"
MODEL_GPU = "yolo26m-pose.pt"
DEFAULT_MODEL = "auto"  # сентинел: resolve_model_path развернёт в MODEL_CPU/MODEL_GPU


class VideoProcessingError(Exception):
    """Ошибка обработки видео.

    Бросается из process_video вместо sys.exit, чтобы функцию можно было
    переиспользовать как библиотеку и тестировать, а решение о завершении
    процесса принимал вызывающий код (__main__).
    """


@dataclass
class Config:
    model_path: str = DEFAULT_MODEL
    target_fps: float = 1.0
    min_interval_sec: float = 0.5
    visibility_threshold: float = 0.5
    vis_weight: float = 0.5
    move_weight: float = 0.5
    crowd_alpha: float = 0.5  # показатель N**alpha для свёртки вкладов людей в score кадра
    iou_threshold: float = 0.3  # порог IoU для ассоциации людей между кадрами
    select_mode: str = "auto"  # режим отбора: threshold | diversity | auto (по интервалу)
    diversity_unmatched_penalty: float = 0.5  # штраф за непарного человека в метрике разнообразия
    frames_keep: float = 0.1  # папка: сколько кадров оставить (>=1 — число, 0<x<1 — доля с людьми)
    frames_min_gap: int = 0  # папка: мин. зазор между отобранными кадрами, в кадрах
    unrelated: bool = False  # кадры папки не связаны (разные сцены) → отбор только diversity
    process_every_n: int = 1
    max_frames: int = 0  # 0 = без лимита; задаётся только бенчем (bench.py), не из CLI/конфига
    save_outputs: bool = True  # бенч ставит False — мерить вычисление без записи кадров/JSON
    inference_size: tuple[int, int] = (1280, 736)  # реальный imgsz YOLO (ширина, высота; кратно 32)
    ransac_threshold: float = 5.0  # порог RANSAC для гомографии компенсации камеры
    min_matches: int = 10  # минимум точек потока для оценки движения камеры
    camera_static_px: float = 1.5  # медианный сдвиг фона ниже порога → камера статична
    seed: int = 0


def load_config(path: str = "config.yaml") -> Config:
    """Загружает настройки из YAML-файла. Если файла нет — возвращает Config по умолчанию."""
    if not os.path.exists(path):
        logger.info("Конфиг %s не найден — дефолты Config", os.path.abspath(path))
        return Config()
    logger.info("Конфиг: %s", os.path.abspath(path))
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    d = Config()  # дефолты — единый источник истины
    return Config(
        model_path=str(raw.get("model_path", d.model_path)),
        target_fps=float(raw.get("target_fps", d.target_fps)),
        min_interval_sec=float(raw.get("min_interval_sec", d.min_interval_sec)),
        visibility_threshold=float(raw.get("visibility_threshold", d.visibility_threshold)),
        vis_weight=float(raw.get("vis_weight", d.vis_weight)),
        move_weight=float(raw.get("move_weight", d.move_weight)),
        crowd_alpha=float(raw.get("crowd_alpha", d.crowd_alpha)),
        iou_threshold=float(raw.get("iou_threshold", d.iou_threshold)),
        select_mode=str(raw.get("select_mode", d.select_mode)),
        diversity_unmatched_penalty=float(
            raw.get("diversity_unmatched_penalty", d.diversity_unmatched_penalty)
        ),
        frames_keep=float(raw.get("frames_keep", d.frames_keep)),
        frames_min_gap=int(raw.get("frames_min_gap", d.frames_min_gap)),
        unrelated=bool(raw.get("unrelated", d.unrelated)),
        process_every_n=int(raw.get("process_every_n", d.process_every_n)),
        inference_size=tuple(raw.get("inference_size", d.inference_size)),
        ransac_threshold=float(raw.get("ransac_threshold", d.ransac_threshold)),
        min_matches=int(raw.get("min_matches", d.min_matches)),
        camera_static_px=float(raw.get("camera_static_px", d.camera_static_px)),
        seed=int(raw.get("seed", d.seed)),
    )


def validate_weights(vis_weight: float, move_weight: float) -> None:
    """Проверяет доли критериев: конечные, неотрицательные, в сумме положительные.

    Внутри normalize_scores веса делятся на свою сумму, поэтому нулевая сумма
    дала бы деление на ноль, NaN/inf — мусорные total_scores (порог станет
    бессмысленным без явной ошибки), а отрицательные доли не имеют смысла.
    """
    if not (math.isfinite(vis_weight) and math.isfinite(move_weight)):
        raise ValueError(
            f"Доли весов должны быть конечными числами: "
            f"vis_weight={vis_weight}, move_weight={move_weight}"
        )
    if vis_weight < 0 or move_weight < 0:
        raise ValueError(
            f"Доли весов не могут быть отрицательными: "
            f"vis_weight={vis_weight}, move_weight={move_weight}"
        )
    if vis_weight + move_weight <= 0:
        raise ValueError("Сумма долей vis_weight + move_weight должна быть > 0")


def validate_crowd_alpha(crowd_alpha: float) -> None:
    """Проверяет показатель crowd-агрегации: конечный и неотрицательный.

    Осмысленный диапазон — [0, 1] (0=сумма, 1=среднее), но больше 1 не запрещаем:
    это просто более агрессивное гашение толпы. Отрицательный alpha раздувал бы
    score с числом людей (N**neg растёт в знаменателе наоборот) — это бессмыслица.
    """
    if not math.isfinite(crowd_alpha):
        raise ValueError(f"crowd_alpha должен быть конечным числом: {crowd_alpha}")
    if crowd_alpha < 0:
        raise ValueError(f"crowd_alpha не может быть отрицательным: {crowd_alpha}")


SELECT_MODES = ("auto", "threshold", "diversity")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")  # расширения для входа «папка картинок»


def validate_select_mode(select_mode: str) -> None:
    """Проверяет, что выбран известный режим отбора (auto/threshold/diversity)."""
    if select_mode not in SELECT_MODES:
        raise ValueError(
            f"select_mode должен быть одним из {SELECT_MODES}, получено: {select_mode!r}"
        )


def resolve_select_mode(
    select_mode: str,
    is_frames_dir: bool = False,
    unrelated: bool = False,
) -> str:
    """Разрешает auto в конкретный режим отбора. Явный режим возвращается как есть.

    Видео (is_frames_dir=False): auto всегда → "threshold" (move-метрика даёт score).

    Папка картинок (is_frames_dir=True): по умолчанию кадры считаются упорядоченными
    (один источник, «первый кадр каждой секунды») → "threshold" по форме позы. Флаг
    unrelated помечает разные сцены без непрерывности → "diversity" — единственный
    случай diversity по умолчанию.
    """
    if select_mode != "auto":
        return select_mode
    if is_frames_dir:
        return "diversity" if unrelated else "threshold"
    return "threshold"


def resolve_model_path(model_path: str) -> str:
    """Разрешает "auto" в конкретные веса по железу. Явный путь возвращается как есть.

    auto: есть CUDA → MODEL_GPU (точнее), иначе → MODEL_CPU (легче). Детект делается
    один раз в родительском процессе (в apply_settings_args, общей для входов),
    выбранный путь кладётся в cfg и так же используется воркерами и в run_info.json.
    Пользовательский --model/config с явным путём приоритетнее и не трогается.
    """
    if model_path != "auto":
        return model_path
    has_cuda = False
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except Exception:  # noqa: BLE001 — torch необязателен для разрешения auto
        pass
    chosen = MODEL_GPU if has_cuda else MODEL_CPU
    logger.info("model_path=auto → %s (%s)", chosen, "GPU" if has_cuda else "CPU")
    return chosen


def validate_frames_args(frames_keep: float, frames_min_gap: int) -> None:
    """Проверяет покадровые параметры папки: доля/число > 0, зазор >= 0."""
    if not math.isfinite(frames_keep) or frames_keep <= 0:
        raise ValueError(f"frames_keep должен быть конечным и > 0: {frames_keep}")
    if frames_min_gap < 0:
        raise ValueError(f"frames_min_gap не может быть отрицательным: {frames_min_gap}")


def set_seed(seed: int) -> None:
    """Фиксирует seed для воспроизводимости (random, numpy, torch — если установлен)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # warn_only=True: не падать, если для какой-то операции нет
        # детерминированной реализации, только предупредить.
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # noqa: BLE001 — torch необязателен для unit-тестов
        pass


def process_video(video_path: str, model: YOLO, cfg: Config) -> None:
    """Обрабатывает одно видео: читает кадры, считает scores, отбирает и сохраняет.

    Публичная точка входа в библиотеку (её же зовёт video.py в режиме --per-video).
    Параметры:
      video_path — путь к видеофайлу;
      model — уже загруженный ultralytics YOLO-pose (вызывающий создаёт его сам, чтобы
        переиспользовать между видео); тип YOLO импортируется лениво — здесь только
        для аннотации;
      cfg — Config (см. load_config / apply_settings_args), задаёт все гиперпараметры.

    Побочный эффект: при cfg.save_outputs пишет результаты рядом с видео
    (<видео без расш.>/selected_frames/ + *_scores.json + run_info.json); при
    save_outputs=False (бенч) только считает, ничего не пишет. Ничего не возвращает.
    Бросает VideoProcessingError при проблемах с входными данными (вместо sys.exit),
    чтобы вызывающий сам решал, завершать ли процесс.
    """
    if not os.path.exists(video_path):
        raise VideoProcessingError(f"Файл не найден: {video_path}")

    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    base_name = os.path.splitext(video_path)[0]
    output_dir = os.path.join(base_name, "selected_frames")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise VideoProcessingError(f"Не удалось открыть видео: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise VideoProcessingError(f"Видео не содержит кадров: {video_path}")
        min_interval_frames = int(cfg.min_interval_sec * fps)

        effective_select = resolve_select_mode(cfg.select_mode)
        diversity = effective_select == "diversity"

        prev_boxes: list[np.ndarray] = []
        prev_poses: list[np.ndarray] = []
        prev_centroids: list[np.ndarray] = []
        prev_gray: np.ndarray | None = None
        vis_scores: dict[int, float] = {}
        move_scores: dict[int, float] = {}
        frame_poses: dict[int, list[np.ndarray]] = {}  # позы по кадрам (для diversity-отбора)
        # inference_size задаёт РЕАЛЬНОЕ разрешение инференса через imgsz YOLO (h, w),
        # без промежуточного cv2.resize — кадр подаётся как есть, YOLO сам делает
        # letterbox, а keypoints возвращает в координатах оригинала.
        imgsz = (cfg.inference_size[1], cfg.inference_size[0])

        frame_count = 0  # все прочитанные кадры (включая пропущенные)
        frames_scored = 0  # только реально обработанные (заскоренные) кадры
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % cfg.process_every_n != 0:
                frame_count += 1
                continue

            if frame_count % 10 == 0:
                logger.info("Обработка кадра %d / %d", frame_count, total_frames)

            results = model.predict(frame, imgsz=imgsz, verbose=False)

            # Единая move-метрика: форма позы (+ перемещение по сцене для threshold).
            # diversity берёт только vis и позы → include_translation=False, gray не нужен.
            curr_gray = None if diversity else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            vis_score, move_score, prev_boxes, prev_poses, prev_centroids = score_frame_move(
                results,
                prev_gray,
                prev_boxes,
                prev_poses,
                prev_centroids,
                curr_gray,
                cfg,
                include_translation=not diversity,
            )
            prev_gray = curr_gray
            vis_scores[frame_count] = vis_score
            if diversity:
                frame_poses[frame_count] = prev_poses
            else:
                move_scores[frame_count] = move_score

            frames_scored += 1
            frame_count += 1
            if cfg.max_frames and frames_scored >= cfg.max_frames:
                break

        if diversity:
            if not vis_scores:
                raise VideoProcessingError(
                    "Не удалось обработать ни одного кадра (YOLO не нашёл людей?)"
                )
            logger.info("Отбор кадров по разнообразию (diversity)")
            target_count = max(int((total_frames / fps) * cfg.target_fps), 1)
            target_count = min(target_count, len(frame_poses))  # не больше, чем кадров с людьми
            wanted = select_diverse(frame_poses, vis_scores, target_count, min_interval_frames, cfg)
            # Артефакты/манифест: total = vis (парного move в этом режиме нет),
            # порог неприменим (отбор не пороговый).
            total_scores = dict(vis_scores)
            threshold = None
        else:
            total_scores = normalize_scores(
                vis_scores, move_scores, cfg.vis_weight, cfg.move_weight
            )
            if not total_scores:
                raise VideoProcessingError(
                    "Не удалось обработать ни одного кадра (YOLO не нашёл людей?)"
                )
            logger.info("Отбор кадров")
            threshold = select_frames(
                total_scores, fps, min_interval_frames, cfg.target_fps, total_frames
            )
            wanted = selected_indices(total_scores, threshold, min_interval_frames)

        # Бенч (save_outputs=False) меряет только вычисление: запись кадров, JSON и
        # манифест — лишний I/O, для замера не нужны, пропускаем.
        if not cfg.save_outputs:
            return

        logger.info("Сохранение")
        saved_indices = save_frames_at(cap, wanted, output_dir)
    finally:
        cap.release()

    save_json(base_name, saved_indices, vis_scores, move_scores, total_scores)
    write_run_manifest(
        base_name,
        video_path,
        cfg,
        fps,
        total_frames,
        frames_scored,
        total_scores,
        threshold,
        saved_indices,
        time.perf_counter() - t0,
        started_at,
    )

    logger.info("Отобрано кадров: %d / %d обработано", len(saved_indices), frames_scored)


def add_settings_args(parser: argparse.ArgumentParser, cfg: Config) -> None:
    """Добавляет флаги, переопределяющие настройки cfg. Общий парсер для входов.

    Дефолты берутся из cfg (config.yaml), флаги их переопределяют. Позиционные
    аргументы (один video / маска видео) каждый скрипт добавляет сам.
    """
    parser.add_argument(
        "--model",
        default=cfg.model_path,
        help=f"путь к весам YOLO-pose (default: {cfg.model_path})",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=cfg.target_fps,
        help=f"целевая частота кадров (default: {cfg.target_fps})",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=cfg.min_interval_sec,
        help=f"мин. интервал между кадрами, сек (default: {cfg.min_interval_sec})",
    )
    parser.add_argument(
        "--process-every",
        type=int,
        default=cfg.process_every_n,
        help=f"обрабатывать каждый N-й кадр (default: {cfg.process_every_n})",
    )
    parser.add_argument(
        "--vis-weight",
        type=float,
        default=cfg.vis_weight,
        help=f"доля visibility-критерия в score (default: {cfg.vis_weight})",
    )
    parser.add_argument(
        "--move-weight",
        type=float,
        default=cfg.move_weight,
        help=f"доля movement-критерия в score (default: {cfg.move_weight})",
    )
    parser.add_argument(
        "--crowd-alpha",
        type=float,
        default=cfg.crowd_alpha,
        help=(
            f"свёртка вкладов людей в score кадра: N**alpha "
            f"(0=сумма, 1=среднее, 0.5=между; default: {cfg.crowd_alpha})"
        ),
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=cfg.iou_threshold,
        help=f"порог IoU для ассоциации людей между кадрами (default: {cfg.iou_threshold})",
    )
    parser.add_argument(
        "--select",
        choices=SELECT_MODES,
        default=cfg.select_mode,
        help=(
            f"режим отбора: threshold (по score), diversity (по разнообразию поз), "
            f"auto (видео/упоряд. фото → threshold, --unrelated → diversity; "
            f"default: {cfg.select_mode})"
        ),
    )
    parser.add_argument(
        "--frames-keep",
        type=float,
        default=cfg.frames_keep,
        help=(
            f"папка картинок: сколько кадров оставить — >=1 абсолютное число, "
            f"0<x<1 доля от кадров с людьми (default: {cfg.frames_keep})"
        ),
    )
    parser.add_argument(
        "--frames-min-gap",
        type=int,
        default=cfg.frames_min_gap,
        help=(
            f"папка картинок: мин. зазор между отобранными, в кадрах "
            f"(default: {cfg.frames_min_gap})"
        ),
    )
    parser.add_argument(
        "--unrelated",
        action="store_true",
        default=cfg.unrelated,
        help="кадры папки не связаны (разные сцены) → отбор только diversity",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=cfg.seed,
        help=f"seed для воспроизводимости (default: {cfg.seed})",
    )


def apply_settings_args(cfg: Config, args: argparse.Namespace) -> None:
    """Переносит значения флагов из args в cfg и валидирует. Общая для всех входов.

    Валидация настроек — здесь, после применения флагов: единая точка для всех входов
    (photos, video, bench); load_config не валидирует.
    """
    cfg.model_path = resolve_model_path(args.model)
    cfg.target_fps = args.target_fps
    cfg.min_interval_sec = args.min_interval
    cfg.vis_weight = args.vis_weight
    cfg.move_weight = args.move_weight
    cfg.crowd_alpha = args.crowd_alpha
    cfg.iou_threshold = args.iou_threshold
    cfg.select_mode = args.select
    cfg.frames_keep = args.frames_keep
    cfg.frames_min_gap = args.frames_min_gap
    cfg.unrelated = args.unrelated
    cfg.process_every_n = args.process_every
    cfg.seed = args.seed
    validate_weights(cfg.vis_weight, cfg.move_weight)
    validate_crowd_alpha(cfg.crowd_alpha)
    validate_select_mode(cfg.select_mode)
    validate_frames_args(cfg.frames_keep, cfg.frames_min_gap)
    if not (math.isfinite(cfg.target_fps) and cfg.target_fps > 0):
        raise ValueError(f"target_fps должен быть конечным и > 0: {cfg.target_fps}")
    if not (math.isfinite(cfg.min_interval_sec) and cfg.min_interval_sec >= 0):
        raise ValueError(f"min_interval_sec должен быть конечным и >= 0: {cfg.min_interval_sec}")
    if cfg.process_every_n < 1:
        raise ValueError(f"process_every_n должен быть >= 1: {cfg.process_every_n}")
    # Голое стоковое имя (yolo*.pt) ultralytics найдёт в weights_dir или скачает сам;
    # путь с каталогом или нестоковое имя должны существовать, иначе опечатка в --model
    # всплывёт только в каждом воркере.
    name = os.path.basename(cfg.model_path)
    stock = cfg.model_path == name and re.fullmatch(r"yolo[\w.-]*\.pt", name)
    if not stock and not os.path.exists(cfg.model_path):  # каталоги *_openvino_model/ тоже
        raise ValueError(f"Файл весов не найден: {cfg.model_path}")

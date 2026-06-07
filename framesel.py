"""
Отбор ключевых кадров из видео с компенсацией движения камеры.

Критерии: visibility (перекрытие точек) + movement (изменение позы).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import cv2
import numpy as np
import yaml

# Тяжёлые ML-зависимости (torch/ultralytics) импортируются лениво — внутри
# __main__ и process_video. Благодаря этому модуль можно импортировать для
# unit-тестов чистой логики без установки torch (важно для быстрого CI).
if TYPE_CHECKING:
    from ultralytics import YOLO
    from ultralytics.engine.results import Results

logger = logging.getLogger("framesel")

# Веса по умолчанию выбираются под железо (model_path: auto):
# CPU — лёгкая yolo26n-pose (быстрый инференс на ядрах);
# GPU — точная yolo26m-pose (на GPU дороже n всего в ~2.8× по времени кадра,
# но заметно выше mAP поз; на CPU была бы в ~5× медленнее, потому там n).
MODEL_CPU = "yolo26n-pose.pt"
MODEL_GPU = "yolo26m-pose.pt"
DEFAULT_MODEL = "auto"  # сентинел: resolve_model_path развернёт в MODEL_CPU/MODEL_GPU

# Максимальный интервал между обрабатываемыми кадрами (сек), при котором ещё можно
# доверять ассоциации треков и move_score. Эмпирическое правило большого пальца для
# спокойного движения человека (промышленные рабочие): дальше этого порога треки
# (model.track) начинают «скакать» по ID и move_score становится ненадёжным.
MAX_SAMPLE_INTERVAL_SEC = 0.2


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
    move_algo: str = "auto"  # алгоритм move: auto | orb (гомография+треки) | pose (bbox-норм+IoU)
    iou_threshold: float = 0.3  # порог IoU для ассоциации людей между кадрами (move_algo=pose)
    select_mode: str = "auto"  # режим отбора: threshold | diversity | auto (по интервалу)
    diversity_unmatched_penalty: float = 0.5  # штраф за непарного человека в метрике разнообразия
    frames_keep: float = 0.1  # папка: сколько кадров оставить (>=1 — число, 0<x<1 — доля с людьми)
    frames_min_gap: int = 0  # папка: мин. зазор между отобранными кадрами, в кадрах
    unrelated: bool = False  # кадры папки не связаны (разные сцены) → отбор только diversity
    process_every_n: int = 1
    max_frames: int = 0  # 0 = без лимита; задаётся только бенчем (bench.py), не из CLI/конфига
    save_outputs: bool = True  # бенч ставит False — мерить вычисление без записи кадров/JSON
    inference_size: tuple[int, int] = (1280, 736)  # реальный imgsz YOLO (ширина, высота; кратно 32)
    orb_features: int = 300
    ransac_threshold: float = 5.0
    min_matches: int = 10
    seed: int = 0


def load_config(path: str = "config.yaml") -> Config:
    """Загружает настройки из YAML-файла. Если файла нет — возвращает Config по умолчанию."""
    if not os.path.exists(path):
        return Config()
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
        move_algo=str(raw.get("move_algo", d.move_algo)),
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
        orb_features=int(raw.get("orb_features", d.orb_features)),
        ransac_threshold=float(raw.get("ransac_threshold", d.ransac_threshold)),
        min_matches=int(raw.get("min_matches", d.min_matches)),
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


MOVE_ALGOS = ("auto", "orb", "pose")
SELECT_MODES = ("auto", "threshold", "diversity")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")  # расширения для входа «папка картинок»


def validate_move_algo(move_algo: str) -> None:
    """Проверяет, что выбран известный алгоритм move (auto/orb/pose)."""
    if move_algo not in MOVE_ALGOS:
        raise ValueError(f"move_algo должен быть одним из {MOVE_ALGOS}, получено: {move_algo!r}")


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

    Видео (is_frames_dir=False): auto всегда → "threshold". Для разреженного видео
    переключается не режим отбора, а алгоритм move (см. resolve_move_algo).

    Папка картинок (is_frames_dir=True): по умолчанию кадры считаются упорядоченными
    (один источник, «первый кадр каждой секунды») → "threshold" (на pose). Флаг
    unrelated помечает разные сцены без непрерывности → "diversity" — единственный
    случай diversity по умолчанию.
    """
    if select_mode != "auto":
        return select_mode
    if is_frames_dir:
        return "diversity" if unrelated else "threshold"
    return "threshold"


def resolve_move_algo(
    move_algo: str, sample_interval_sec: float, is_frames_dir: bool = False
) -> str:
    """Разрешает auto в orb/pose. Явный алгоритм возвращается как есть.

    Папка картинок → всегда "pose": гомография между дискретными фото бессмысленна.
    Видео: при плотном интервале (<= MAX_SAMPLE_INTERVAL_SEC) надёжнее "orb" (богаче
    сигнал — перемещение по сцене + поза); при разреженном orb деградирует → "pose".
    Интервал = process_every_n / fps, поэтому учитывается и прореживание кадров.
    """
    if move_algo != "auto":
        return move_algo
    if is_frames_dir:
        return "pose"
    return "orb" if sample_interval_sec <= MAX_SAMPLE_INTERVAL_SEC else "pose"


def resolve_model_path(model_path: str) -> str:
    """Разрешает "auto" в конкретные веса по железу. Явный путь возвращается как есть.

    auto: есть CUDA → MODEL_GPU (точнее), иначе → MODEL_CPU (легче). Детект делается
    один раз в родительском процессе (в apply_settings_args, общей для framesel и batch),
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


def frames_target_count(n_total: int, frames_keep: float) -> int:
    """Сколько кадров оставить из папки (покадрово, без выдуманного fps).

    frames_keep >= 1  → абсолютное число кадров (округляется, ограничивается n_total);
    0 < frames_keep < 1 → доля от всех кадров. Результат всегда в [1, n_total].
    """
    target = int(frames_keep) if frames_keep >= 1 else int(n_total * frames_keep)
    return max(1, min(target, n_total))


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


def compute_homography(
    frame: np.ndarray,
    results: list[Results],
    orb: cv2.ORB,
    bf: cv2.BFMatcher,
    prev_kp: tuple | None,
    prev_des: np.ndarray | None,
    cfg: Config,
) -> tuple[np.ndarray | None, tuple, np.ndarray | None]:
    """Вычисляет гомографию текущего кадра → предыдущий (компенсация движения камеры)."""
    mask_roi = np.ones(frame.shape[:2], dtype=np.uint8) * 255
    for r in results:
        if r.boxes is not None and r.boxes.xyxy is not None:
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(mask_roi, (x1, y1), (x2, y2), 0, -1)

    kp_curr, des_curr = orb.detectAndCompute(frame, mask_roi)

    # H_to_prev отображает точки текущего кадра → предыдущий (forward-трансформ
    # для стабилизации поз). findHomography(dst→src) даёт именно это отображение.
    H_to_prev = None
    if prev_des is not None and des_curr is not None and len(des_curr) > 0:
        matches = bf.match(prev_des, des_curr)
        matches = sorted(matches, key=lambda x: x.distance)
        if len(matches) >= cfg.min_matches:
            src_pts = np.float32([prev_kp[m.queryIdx].pt for m in matches])
            dst_pts = np.float32([kp_curr[m.trainIdx].pt for m in matches])
            H, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, cfg.ransac_threshold)
            if H is not None:
                H_to_prev = H

    return H_to_prev, kp_curr, des_curr


def aggregate_crowd(per_person: list[float], alpha: float) -> float:
    """Сворачивает вклады отдельных людей в один score кадра сублинейно: sum / N**alpha.

    Управляет «перекосом по числу людей» одним показателем:
    - alpha = 0   → чистая сумма: больше людей → линейно выше (кадр выигрывает за счёт толпы);
    - alpha = 1   → среднее: число людей не влияет вовсе;
    - alpha = 0.5 → между ними (дефолт): больше людей → выше, но с убывающей отдачей.

    Пустой список → 0.0 (нет людей/совпадений — нечего агрегировать). N — длина
    списка вкладывающихся людей: для vis это люди с перекрытием, для move —
    сопоставленные с предыдущим кадром (см. score_frame).
    """
    n = len(per_person)
    if n == 0:
        return 0.0
    return sum(per_person) / (n**alpha)


def _vis_contrib(conf_row: np.ndarray, visibility_threshold: float) -> float:
    """Occlusion-штраф одного человека: сумма по точкам ниже порога confidence.

    Чем сильнее точка перекрыта (ниже conf), тем больше вклад. Общий для обоих
    путей скоринга (score_frame и score_frame_pose), чтобы формула не разъехалась.
    """
    penalty = 0.0
    for conf in conf_row:
        if conf < visibility_threshold:
            penalty += (visibility_threshold - float(conf)) * 2.0
    return penalty


def score_frame(
    results: list[Results],
    H_to_prev: np.ndarray | None,
    sw: int,
    sh: int,
    prev_landmarks: dict[int, np.ndarray],
    cfg: Config,
) -> tuple[float, float, dict[int, np.ndarray]]:
    """Считает (vis_score, move_score, new_landmarks) для одного кадра.

    new_landmarks — обновлённые нормированные позы по track-id (для сравнения
    со следующим кадром). Возвращает ровно три значения — на эту арность
    завязаны распаковка в process_video и тест test_score_frame_returns_triple.
    """
    # Вклад каждого человека копим отдельно, затем сворачиваем через aggregate_crowd
    # (sum / N**crowd_alpha) — чтобы число людей в кадре не задирало score линейно.
    vis_contribs: list[float] = []  # по людям с перекрытием точек
    move_contribs: list[float] = []  # по людям, сопоставленным с предыдущим кадром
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

            if H_to_prev is not None:
                person_px = person_raw.reshape(1, -1, 2)
                person_stab = cv2.perspectiveTransform(person_px, H_to_prev)
                person_stab_norm = (person_stab.reshape(-1, 2) / [sw, sh]).astype(np.float32)
            else:
                person_stab_norm = person_raw_norm

            if r.keypoints.conf is not None:
                conf_row = r.keypoints.conf.cpu().numpy()[i]
                vis_person = _vis_contrib(conf_row, cfg.visibility_threshold)
                # Полностью видимые люди (vis_person == 0) не идут в N, иначе зрители
                # без перекрытия разбавляли бы среднее и занижали score кадра.
                if vis_person > 0:
                    vis_contribs.append(vis_person)

            if tid in prev_landmarks:
                diff = np.mean(np.linalg.norm(person_stab_norm - prev_landmarks[tid], axis=1))
                move_contribs.append(float(diff) * 1000)

            new_landmarks[tid] = person_raw_norm

    vis_score = aggregate_crowd(vis_contribs, cfg.crowd_alpha)
    move_score = aggregate_crowd(move_contribs, cfg.crowd_alpha)
    return vis_score, move_score, new_landmarks


def bbox_normalize(keypoints: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Нормирует точки человека в [0, 1] относительно его bbox (xyxy).

    В отличие от нормировки по кадру, это инвариантно к пану/зуму камеры: бокс
    едет и масштабируется вместе с человеком, поэтому пан/зум сокращаются, а в
    «движении» остаётся только изменение формы тела. Поэтому гомография не нужна.
    Вырожденная сторона бокса (0) заменяется на 1 — защита от inf/nan.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    w = (x2 - x1) or 1.0
    h = (y2 - y1) or 1.0
    return ((keypoints - [x1, y1]) / [w, h]).astype(np.float32)


def iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """IoU двух боксов xyxy. 0, если не пересекаются или площадь объединения нулевая."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def associate_by_iou(
    prev_boxes: list[np.ndarray], curr_boxes: list[np.ndarray], iou_threshold: float
) -> dict[int, int]:
    """Жадно сопоставляет текущих людей с предыдущими по боксам — замена трекеру.

    Возвращает {curr_idx: prev_idx}. Идём по парам в порядке убывания IoU и
    забираем каждого человека только один раз; пары ниже порога не сопоставляем.
    Не зависит от FPS (нет накопления состояния трекера), поэтому работает там, где
    model.track «скачет» по ID — на низком FPS / разреженном наборе кадров.
    """
    pairs = []
    for ci, cb in enumerate(curr_boxes):
        for pi, pb in enumerate(prev_boxes):
            v = iou(cb, pb)
            if v >= iou_threshold:
                pairs.append((v, ci, pi))
    pairs.sort(key=lambda t: t[0], reverse=True)

    matched_curr: set[int] = set()
    matched_prev: set[int] = set()
    result: dict[int, int] = {}
    for _, ci, pi in pairs:
        if ci in matched_curr or pi in matched_prev:
            continue
        result[ci] = pi
        matched_curr.add(ci)
        matched_prev.add(pi)
    return result


def score_frame_pose(
    results: list[Results],
    prev_boxes: list[np.ndarray],
    prev_poses: list[np.ndarray],
    cfg: Config,
) -> tuple[float, float, list[np.ndarray], list[np.ndarray]]:
    """move_algo=pose: vis как обычно; move — изменение нормированной по bbox позы.

    Людей между кадрами сопоставляет по IoU боксов (associate_by_iou), а не по
    track-id, и меряет движение в bbox-нормированных координатах (bbox_normalize) —
    без гомографии. Возвращает (vis_score, move_score, curr_boxes, curr_poses);
    боксы/позы текущего кадра идут в prev_* для следующего кадра.
    """
    vis_contribs: list[float] = []
    curr_boxes: list[np.ndarray] = []
    curr_poses: list[np.ndarray] = []

    for r in results:
        if r.keypoints is None or r.boxes is None:
            continue
        kpts = r.keypoints.xy.cpu().numpy()
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
        for i in range(kpts.shape[0]):
            box = boxes[i]
            curr_boxes.append(box)
            curr_poses.append(bbox_normalize(kpts[i], box))
            if confs is not None:
                vis_person = _vis_contrib(confs[i], cfg.visibility_threshold)
                if vis_person > 0:
                    vis_contribs.append(vis_person)

    move_contribs: list[float] = []
    if prev_boxes:
        matching = associate_by_iou(prev_boxes, curr_boxes, cfg.iou_threshold)
        for ci, pi in matching.items():
            diff = float(np.mean(np.linalg.norm(curr_poses[ci] - prev_poses[pi], axis=1)))
            move_contribs.append(diff * 1000)

    vis_score = aggregate_crowd(vis_contribs, cfg.crowd_alpha)
    move_score = aggregate_crowd(move_contribs, cfg.crowd_alpha)
    return vis_score, move_score, curr_boxes, curr_poses


def normalize_scores(
    vis_scores: dict[int, float],
    move_scores: dict[int, float],
    vis_weight: float = 0.5,
    move_weight: float = 0.5,
) -> dict[int, float]:
    """Нормализует vis и move scores в [0, 100] и возвращает их взвешенную сумму.

    vis_weight/move_weight — доли критериев. Делятся на свою сумму, поэтому важно
    только соотношение: 0.7/0.3, 7/3 и 2/1 дадут одинаковый результат. При равных
    весах (дефолт 0.5/0.5) это среднее — оба критерия влияют поровну, как раньше.
    Абсолютный масштаб total на отбор не влияет: порог select_frames берётся из
    самих данных, а не задан числом.
    """
    w_total = vis_weight + move_weight
    vis_w = vis_weight / w_total
    move_w = move_weight / w_total

    vis_min, vis_max = min(vis_scores.values()), max(vis_scores.values())
    vis_range = vis_max - vis_min or 1

    move_min, move_max = min(move_scores.values()), max(move_scores.values())
    move_range = move_max - move_min or 1

    total_scores = {}
    for idx in vis_scores:
        vis_norm = (vis_scores[idx] - vis_min) / vis_range * 100
        move_norm = (move_scores[idx] - move_min) / move_range * 100
        total_scores[idx] = vis_w * vis_norm + move_w * move_norm

    return total_scores


def selected_indices(
    total_scores: dict[int, float],
    threshold: float,
    min_interval_frames: int,
) -> list[int]:
    """Индексы кадров со score не ниже порога и с соблюдением мин. интервала.

    Сравнение инклюзивное (>=), чтобы при равных score порог не отбросил все
    кадры. Один и тот же критерий используют и select_frames (подбор порога), и
    save_frames (сохранение), чтобы подсчёт и сохранение не разъезжались.
    """
    result: list[int] = []
    last_selected = -min_interval_frames - 1
    for idx in sorted(total_scores):
        if total_scores[idx] >= threshold and (idx - last_selected) >= min_interval_frames:
            result.append(idx)
            last_selected = idx
    return result


def select_threshold(
    total_scores: dict[int, float],
    target_count: int,
    min_interval_frames: int,
) -> float:
    """Подбирает наибольший порог score, при котором отобранных кадров всё ещё >= target_count.

    Идёт от низкого порога к высокому — так фактическое число кадров оказывается
    ближайшим к целевому сверху. Если цель недостижима из-за min-интервала,
    возвращает минимальный порог (максимум кадров). Ядро отбора по порогу,
    независимое от того, как посчитан target_count (видео — от fps, папка — от доли).
    """
    score_min = min(total_scores.values())
    score_max = max(total_scores.values())
    step = (score_max - score_min) / 1000
    if step == 0:
        # Все score одинаковы — порог равен значению (инклюзивный >= всё равно
        # отберёт кадры, а не пустое множество).
        return score_min

    # Старт со score_min, чтобы кадр с минимальным score тоже мог попасть в выборку.
    threshold = score_min
    best = threshold
    for _ in range(2001):
        count = len(selected_indices(total_scores, threshold, min_interval_frames))
        if count < target_count:
            return best
        best = threshold
        threshold += step

    raise RuntimeError(
        f"Не удалось подобрать порог за 2001 итераций "
        f"(target={target_count}, range=[{score_min:.1f}, {score_max:.1f}])"
    )


def select_frames(
    total_scores: dict[int, float],
    fps: float,
    min_interval_frames: int,
    target_fps: float,
    total_frames: int,
) -> float:
    """Подбирает порог под целевую частоту ~target_fps кадров/сек (путь видео).

    target_count считается от реальной длительности видео (total_frames/fps): при
    process_every_n>1 в total_scores попадает меньше кадров, и len(total_scores)/fps
    занижало бы длительность. Сам подбор порога — в select_threshold.
    """
    target_count = max(int((total_frames / fps) * target_fps), 1)
    return select_threshold(total_scores, target_count, min_interval_frames)


def pose_distance(pose_a: np.ndarray, pose_b: np.ndarray) -> float:
    """Расстояние между двумя позами: среднее L2 по точкам (bbox-нормированным)."""
    return float(np.mean(np.linalg.norm(pose_a - pose_b, axis=1)))


def match_poses(poses_a: list[np.ndarray], poses_b: list[np.ndarray]) -> list[tuple[int, int]]:
    """Жадно сопоставляет позы двух кадров по близости (ближайшие пары первыми).

    Каждую позу берём не более одного раза. Возвращает список пар (ia, ib).
    Сопоставление по самой метрике (Chamfer-подобно) — трекер/порядок людей не нужны.
    """
    pairs = []
    for ia, pa in enumerate(poses_a):
        for ib, pb in enumerate(poses_b):
            pairs.append((pose_distance(pa, pb), ia, ib))
    pairs.sort(key=lambda t: t[0])  # по возрастанию: ближайшие сначала

    used_a: set[int] = set()
    used_b: set[int] = set()
    result: list[tuple[int, int]] = []
    for _, ia, ib in pairs:
        if ia in used_a or ib in used_b:
            continue
        result.append((ia, ib))
        used_a.add(ia)
        used_b.add(ib)
    return result


def frame_distance(poses_a: list[np.ndarray], poses_b: list[np.ndarray], cfg: Config) -> float:
    """Расстояние между двумя кадрами по набору поз (для отбора по разнообразию).

    Сопоставляет людей (match_poses), берёт расстояния по парам, а непарных людей
    (разный состав) штрафует фиксированным diversity_unmatched_penalty. Всё вместе
    сворачивается через aggregate_crowd(crowd_alpha) — то есть count-инвариантно
    так же, как vis/move: число людей само по себе расстояние не раздувает.
    Два пустых кадра → 0.0.
    """
    na, nb = len(poses_a), len(poses_b)
    if na == 0 and nb == 0:
        return 0.0

    matches = match_poses(poses_a, poses_b)
    contribs = [pose_distance(poses_a[ia], poses_b[ib]) for ia, ib in matches]
    n_unmatched = (na - len(matches)) + (nb - len(matches))
    contribs.extend([cfg.diversity_unmatched_penalty] * n_unmatched)
    return aggregate_crowd(contribs, cfg.crowd_alpha)


def select_diverse(
    frame_poses: dict[int, list[np.ndarray]],
    vis_scores: dict[int, float],
    target_count: int,
    min_interval_frames: int,
    cfg: Config,
) -> list[int]:
    """Отбирает ~target_count максимально непохожих кадров (farthest-point sampling).

    Старт — кадр с наибольшим vis_score (самый «нагруженный»). Дальше каждый раз
    добавляем кадр, максимально далёкий (по frame_distance) от уже выбранных —
    «самый новый». Соблюдается min_interval_frames по индексу. Не нужны ни ассоциация
    по треку, ни порядок кадров, поэтому работает на низком FPS и разных сценах.
    """
    indices = sorted(frame_poses)
    if not indices:
        return []

    seed = max(indices, key=lambda i: vis_scores.get(i, 0.0))
    selected = [seed]

    def respects_interval(idx: int) -> bool:
        return all(abs(idx - c) >= min_interval_frames for c in selected)

    while len(selected) < target_count:
        best_idx: int | None = None
        best_min_dist = -1.0
        for i in indices:
            if i in selected:
                continue
            if min_interval_frames > 0 and not respects_interval(i):
                continue
            min_dist = min(frame_distance(frame_poses[i], frame_poses[c], cfg) for c in selected)
            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_idx = i
        if best_idx is None:  # ни один кадр не проходит по интервалу — стоп
            break
        selected.append(best_idx)

    return sorted(selected)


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


def process_video(
    video_path: str, model: YOLO, cfg: Config, timings: dict[str, float] | None = None
) -> None:
    """Обрабатывает одно видео: читает кадры, считает scores, отбирает и сохраняет.

    Бросает VideoProcessingError при проблемах с входными данными (вместо sys.exit).
    Если передан timings, в него суммируются секунды по стадиям (decode / infer /
    homography / score) — для profile.py; на остальные вызовы не влияет.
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

        sample_interval_sec = cfg.process_every_n / fps
        effective_select = resolve_select_mode(cfg.select_mode)
        effective_move_algo = resolve_move_algo(cfg.move_algo, sample_interval_sec)
        diversity = effective_select == "diversity"
        # Трекер (model.track) нужен только пути threshold+orb — он читает boxes.id.
        # pose ассоциирует по IoU, diversity вообще не сопоставляет по соседям → им
        # хватает predict без трекера (быстрее, детерминированнее).
        use_tracker = effective_select == "threshold" and effective_move_algo == "orb"

        if cfg.move_algo == "auto" and not diversity:
            logger.info(
                "Видео: интервал %.3f с → авто move_algo=%s",
                sample_interval_sec,
                effective_move_algo,
            )
        # Предупреждение — когда orb выбран ЯВНО на разреженном видео: оно про
        # деградацию ассоциации треков. (move_algo=auto на разреженном уже сам уходит
        # в pose, поэтому сюда не попадает — пугать незачем.)
        if use_tracker and sample_interval_sec > MAX_SAMPLE_INTERVAL_SEC:
            logger.warning(
                "Интервал между обрабатываемыми кадрами %.3f с > порога %.3f с "
                "(fps=%.1f, process_every_n=%d): при таком интервале ассоциация треков "
                "(model.track) деградирует и move_score может быть неточным. "
                "Используйте --move-algo pose или --move-algo auto",
                sample_interval_sec,
                MAX_SAMPLE_INTERVAL_SEC,
                fps,
                cfg.process_every_n,
            )

        orb = cv2.ORB_create(nfeatures=cfg.orb_features)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        prev_kp, prev_des = None, None
        prev_landmarks: dict[int, np.ndarray] = {}  # для move_algo=orb (по track-id)
        prev_boxes: list[np.ndarray] = []  # для move_algo=pose (ассоциация по IoU)
        prev_poses: list[np.ndarray] = []
        vis_scores: dict[int, float] = {}
        move_scores: dict[int, float] = {}
        frame_poses: dict[int, list[np.ndarray]] = {}  # позы по кадрам (для diversity-отбора)
        # inference_size задаёт РЕАЛЬНОЕ разрешение инференса через imgsz YOLO (h, w),
        # без промежуточного cv2.resize — кадр подаётся как есть, YOLO сам делает
        # letterbox, а keypoints возвращает в координатах оригинала.
        imgsz = (cfg.inference_size[1], cfg.inference_size[0])

        frame_count = 0  # все прочитанные кадры (включая пропущенные)
        frames_scored = 0  # только реально обработанные (заскоренные) кадры
        t_decode = t_infer = t_homo = t_score = 0.0  # суммы по стадиям (для profile.py)
        perf = time.perf_counter
        while cap.isOpened():
            _t = perf()
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % cfg.process_every_n != 0:
                frame_count += 1
                continue
            t_decode += perf() - _t

            if frame_count % 10 == 0:
                logger.info("Обработка кадра %d / %d", frame_count, total_frames)

            _t = perf()
            if use_tracker:
                # track = детектор + поза + трекер: путь threshold+orb читает boxes.id.
                results = model.track(frame, imgsz=imgsz, persist=True, verbose=False)
            else:
                # pose/diversity не используют id → predict без трекера: быстрее,
                # детерминированнее, снимает требование «состояние трекера не делится
                # между видео» (см. batch.py). ВНИМАНИЕ: t_infer тут без стадии трекинга,
                # поэтому infer-время track- и predict-путей напрямую не сравнимо.
                results = model.predict(frame, imgsz=imgsz, verbose=False)
            t_infer += perf() - _t

            if diversity:
                # diversity-режим: парный move не нужен — копим только vis и набор поз кадра.
                _t = perf()
                vis_score, _move, _boxes, curr_poses = score_frame_pose(results, [], [], cfg)
                t_score += perf() - _t
                vis_scores[frame_count] = vis_score
                frame_poses[frame_count] = curr_poses
            elif effective_move_algo == "orb":
                # нормировка точек — по реальному размеру кадра (раньше — по inference_size)
                sw, sh = frame.shape[1], frame.shape[0]
                _t = perf()
                H_to_prev, prev_kp, prev_des = compute_homography(
                    frame, results, orb, bf, prev_kp, prev_des, cfg
                )
                t_homo += perf() - _t

                _t = perf()
                vis_score, move_score, new_landmarks = score_frame(
                    results, H_to_prev, sw, sh, prev_landmarks, cfg
                )
                t_score += perf() - _t
                prev_landmarks.update(new_landmarks)
                vis_scores[frame_count] = vis_score
                move_scores[frame_count] = move_score
            else:  # threshold + pose: без гомографии, ассоциация по IoU боксов
                _t = perf()
                vis_score, move_score, prev_boxes, prev_poses = score_frame_pose(
                    results, prev_boxes, prev_poses, cfg
                )
                t_score += perf() - _t
                vis_scores[frame_count] = vis_score
                move_scores[frame_count] = move_score

            frames_scored += 1
            frame_count += 1
            if cfg.max_frames and frames_scored >= cfg.max_frames:
                break

        if timings is not None:
            timings["decode"] = timings.get("decode", 0.0) + t_decode
            timings["infer"] = timings.get("infer", 0.0) + t_infer
            timings["homography"] = timings.get("homography", 0.0) + t_homo
            timings["score"] = timings.get("score", 0.0) + t_score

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


def process_frames_dir(frames_dir: str, model: YOLO, cfg: Config) -> None:
    """Обрабатывает папку картинок (например «первый кадр каждой секунды» из видео).

    Кадры — дискретный набор без оси времени, поэтому никакого fps: число кадров
    задаётся покадрово (frames_keep — доля или абсолютное число), зазор — frames_min_gap
    в кадрах. Компенсация камеры гомографией (orb) на дискретном наборе бессмысленна,
    поэтому путь всегда на model.predict и использует только pose/diversity. Режим
    выбирает resolve_select_mode: по умолчанию кадры считаются упорядоченными
    (threshold на pose), флаг unrelated → diversity.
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

        # imgsz YOLO (h, w) — реальное разрешение инференса, без cv2.resize (см. process_video)
        results = model.predict(
            frame, imgsz=(cfg.inference_size[1], cfg.inference_size[0]), verbose=False
        )
        if diversity:
            vis_score, _move, _boxes, curr_poses = score_frame_pose(results, [], [], cfg)
            vis_scores[idx] = vis_score
            frame_poses[idx] = curr_poses
        else:  # threshold + pose
            vis_score, move_score, prev_boxes, prev_poses = score_frame_pose(
                results, prev_boxes, prev_poses, cfg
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


def process_source(source: str, model: YOLO, cfg: Config) -> None:
    """Диспетчер входа: папка картинок → process_frames_dir, иначе видеофайл → process_video."""
    if os.path.isdir(source):
        process_frames_dir(source, model, cfg)
    else:
        process_video(source, model, cfg)


def add_settings_args(parser: argparse.ArgumentParser, cfg: Config) -> None:
    """Добавляет флаги, переопределяющие настройки cfg. Общие для framesel и batch.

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
        "--move-algo",
        choices=MOVE_ALGOS,
        default=cfg.move_algo,
        help=(
            f"алгоритм movement (для видео): auto (orb при плотном FPS, pose при "
            f"разрежённом), orb (гомография+треки), pose (bbox-норма+IoU); "
            f"default: {cfg.move_algo}"
        ),
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=cfg.iou_threshold,
        help=f"порог IoU для ассоциации людей (move_algo=pose; default: {cfg.iou_threshold})",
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
        "--orb-features",
        type=int,
        default=cfg.orb_features,
        help=f"число ORB-фич (default: {cfg.orb_features})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=cfg.seed,
        help=f"seed для воспроизводимости (default: {cfg.seed})",
    )


def apply_settings_args(cfg: Config, args: argparse.Namespace) -> None:
    """Переносит значения флагов из args в cfg и валидирует. Общая для framesel и batch.

    Валидация долей критериев (vis/move) здесь (после применения CLI) — единая точка
    для обоих входов: и framesel, и batch вызывают эту функцию, поэтому в load_config её больше нет.
    """
    cfg.model_path = resolve_model_path(args.model)
    cfg.target_fps = args.target_fps
    cfg.min_interval_sec = args.min_interval
    cfg.vis_weight = args.vis_weight
    cfg.move_weight = args.move_weight
    cfg.crowd_alpha = args.crowd_alpha
    cfg.move_algo = args.move_algo
    cfg.iou_threshold = args.iou_threshold
    cfg.select_mode = args.select
    cfg.frames_keep = args.frames_keep
    cfg.frames_min_gap = args.frames_min_gap
    cfg.unrelated = args.unrelated
    cfg.process_every_n = args.process_every
    cfg.orb_features = args.orb_features
    cfg.seed = args.seed
    validate_weights(cfg.vis_weight, cfg.move_weight)
    validate_crowd_alpha(cfg.crowd_alpha)
    validate_move_algo(cfg.move_algo)
    validate_select_mode(cfg.select_mode)
    validate_frames_args(cfg.frames_keep, cfg.frames_min_gap)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    parser = argparse.ArgumentParser(
        description="Отбор ключевых кадров из видео или папки картинок"
    )
    parser.add_argument("source", help="путь к видеофайлу ИЛИ папке с картинками")
    add_settings_args(parser, cfg)
    args = parser.parse_args()

    try:
        apply_settings_args(cfg, args)
    except ValueError as exc:
        parser.error(str(exc))  # чистый вывод usage + сообщение, exit(2)
    set_seed(cfg.seed)

    from ultralytics import YOLO

    model = YOLO(cfg.model_path)

    try:
        process_source(args.source, model, cfg)
    except VideoProcessingError as exc:
        logger.error("%s", exc)
        sys.exit(1)

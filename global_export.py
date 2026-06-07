"""Глобальный экспорт кадров для разметки — отдельный, легко откатываемый режим.

Зачем отдельный файл: это специальный режим вывода (возможно разовый), сознательно
изолированный от framesel.py / batch.py, чтобы основной код не трогать и можно было
откатиться, просто удалив global_export.py и test_global_export.py.

Что делает, в отличие от обычного прогона:
  * источник истины — groups.yaml: обрабатываются ТОЛЬКО перечисленные там видео;
  * представленность групп выравнивается по их суммарной длине (короткие группы —
    выше множитель к target_fps, длинные — ниже), см. compute_group_multipliers;
  * все кадры падают в ОДНУ папку с именем <priority>_<videoname>_frame<#frame>.jpg,
    где priority — ГЛОБАЛЬНЫЙ ранг по интересности (0 = самый интересный во всём
    наборе), дополненный нулями, чтобы алфавитная сортировка = порядок по убыванию
    интересности.

Своя move-метрика (score_frame_move) — сопоставимая между видео для глобального ранга:
  * move = изменение формы позы (bbox-нормировка) + перемещение по сцене (сдвиг
    центроида, нормированный на размер bbox → единицы тела, инвариант к дистанции);
  * движение камеры компенсируется гомографией по фону, которая считается ТОЛЬКО
    когда камера реально движется (Lucas–Kanade по фону, без ORB на каждом кадре);
  * этим move учитывает и «человек двигается по сцене», и «машет руками на месте»,
    оставаясь сопоставимым между видео (в отличие от orb-движения в долях кадра).

Ограничение режима: select_mode по сути threshold (глобальный ранг строится по
score; diversity сопоставимого скаляра интересности не даёт).

Два этапа:
  1) скоринг по каждому видео (параллельно, своя модель в процессе) → СЫРЫЕ vis/move
     отобранных кадров. Отбор кадров идёт на ЛОКАЛЬНОЙ нормировке (как в обычном
     прогоне) и от состава батча НЕ зависит — меняет его только групповой множитель
     к target_fps (через число кадров);
  2) глобальная нормировка vis/move по всему пулу отобранных кадров → total → ранг →
     раскладка кадров в общую папку (параллельно).

ВНИМАНИЕ: тонкий цикл декодирования (pose-путь) и сохранение кадров здесь
продублированы из framesel.process_video намеренно — ради изоляции. Если скоринг в
framesel поменяют, эту копию надо будет синхронизировать вручную.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import logging
import multiprocessing as mp
import os

import cv2
import numpy as np
import yaml

from framesel import (
    Config,
    _vis_contrib,  # приватный кирпич occlusion-штрафа одного человека
    aggregate_crowd,
    associate_by_iou,
    bbox_normalize,
    load_config,
    normalize_scores,
    resolve_model_path,
    select_threshold,
    selected_indices,
    set_seed,
)

logger = logging.getLogger("global_export")

PRIORITY_WIDTH = 6  # ширина zero-pad для priority (хватит до 10^6 кадров)
FRAME_WIDTH = 6  # ширина zero-pad для номера кадра в имени

DEFAULT_SEARCH_DIRS = [".", "vids"]
DEFAULT_EXTS = ["mp4"]
DEFAULT_STRENGTH = 0.4  # сила выравнивания: 0 — выкл, 1 — полное выравнивание по длине
DEFAULT_CAP = 4.0  # потолок множителя (и пол 1/cap) — защита от очень коротких групп

# Консервативная оценка для --workers auto на GPU (как в batch.py).
PER_WORKER_VRAM_GB = 1.5
VRAM_HEADROOM = 0.8

# Параметры move-метрики (форма позы + перемещение по сцене) и детекции движения камеры.
FLOW_MAX_POINTS = 200  # точек фона для оптического потока (детекция движения камеры)
FLOW_QUALITY = 0.01  # порог качества углов goodFeaturesToTrack
FLOW_MIN_DISTANCE = 8  # мин. расстояние между точками потока, px
CAMERA_STATIC_PX = 1.5  # медианный сдвиг фона ниже порога → камера статична (гомография не нужна)
MOVE_SHAPE_WEIGHT = 1.0  # вклад изменения формы позы (взмахи, наклоны на месте)
MOVE_TRANSLATE_WEIGHT = 1.0  # вклад перемещения по сцене (в единицах размера тела)
MOVE_SCALE = 1000.0  # общий масштаб move (перед глобальной нормировкой не влияет на ранг)


# --------------------------------------------------------------------------- #
# Этап 0: группы, поиск файлов, множители
# --------------------------------------------------------------------------- #
def parse_groups_file(path: str) -> dict[str, list[str]]:
    """Читает groups.yaml в {имя_группы: [имена видео]}.

    Имя видео — basename без расширения. Номер группы приводится к строке (метка для
    логов; порядок/важность групп не учитываются). Пустые группы игнорируются. Одно
    видео в двух группах — ошибка.
    """
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    groups_raw = raw.get("groups", {})
    if not isinstance(groups_raw, dict):
        raise ValueError(f"{path}: ожидался ключ 'groups' с отображением группа→список видео")

    groups: dict[str, list[str]] = {}
    seen: dict[str, str] = {}  # имя видео → группа, где уже встречено
    for gid, vids in groups_raw.items():
        vids = vids or []
        if not vids:
            continue  # пустую группу молча пропускаем
        gname = str(gid)
        names: list[str] = []
        for v in vids:
            name = str(v)
            if name in seen:
                raise ValueError(
                    f"Видео {name!r} указано в двух группах: {seen[name]!r} и {gname!r}"
                )
            seen[name] = gname
            names.append(name)
        groups[gname] = names

    if not groups:
        raise ValueError(f"{path}: нет ни одной непустой группы")
    return groups


def build_file_index(search_dirs: list[str], exts: list[str]) -> dict[str, list[str]]:
    """Строит индекс basename→[пути] по каталогам поиска (расширение без учёта регистра)."""
    exts_norm = {e.lower().lstrip(".") for e in exts}
    index: dict[str, list[str]] = {}
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for entry in os.scandir(d):
            if not entry.is_file():
                continue
            stem, ext = os.path.splitext(entry.name)
            if ext.lower().lstrip(".") in exts_norm:
                index.setdefault(stem, []).append(entry.path)
    return index


def resolve_video_paths(
    names: list[str], search_dirs: list[str], exts: list[str]
) -> dict[str, str]:
    """Сопоставляет каждое имя видео из групп с файлом на диске.

    Не найдено ни одного файла — ошибка (имя в группах есть, файла нет). Найдено в
    нескольких местах — ошибка (неоднозначность, чтобы молча не взять не тот файл).
    Все проблемы собираются и сообщаются разом, а не падаем на первой.
    """
    index = build_file_index(search_dirs, exts)
    paths: dict[str, str] = {}
    missing: list[str] = []
    ambiguous: list[tuple[str, list[str]]] = []
    for name in names:
        found = index.get(name, [])
        if not found:
            missing.append(name)
        elif len(found) > 1:
            ambiguous.append((name, found))
        else:
            paths[name] = found[0]

    problems: list[str] = []
    if missing:
        problems.append(
            f"не найдены файлы для {len(missing)} видео (искал в {search_dirs}, "
            f"расширения {sorted({e.lower().lstrip('.') for e in exts})}): {missing}"
        )
    if ambiguous:
        problems.append(f"неоднозначные совпадения (несколько файлов): {ambiguous}")
    if problems:
        raise FileNotFoundError("; ".join(problems))
    return paths


def video_duration_sec(path: str) -> float:
    """Длительность видео в секундах из метаданных (без декодирования кадров)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Не удалось открыть видео: {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0:
            fps = 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    return n / fps if n > 0 else 0.0


def compute_group_multipliers(
    groups: dict[str, list[str]],
    durations: dict[str, float],
    strength: float,
    cap: float,
) -> dict[str, float]:
    """Множитель к target_fps на каждое видео по суммарной длине его группы.

    множитель_группы = clamp((L_сред / L_группы) ** strength, 1/cap, cap), где
    L_сред — среднее L_группы по группам. strength=0 → все множители = 1.0 (выкл).
    Все видео одной группы получают одинаковый множитель.
    """
    group_len = {g: sum(durations[n] for n in names) for g, names in groups.items()}
    lengths = list(group_len.values())
    l_avg = sum(lengths) / len(lengths) if lengths else 1.0

    scale: dict[str, float] = {}
    for g, names in groups.items():
        lg = group_len[g] or 1e-9  # защита от деления на ноль (группа нулевой длины)
        raw = (l_avg / lg) ** strength
        clamped = min(max(raw, 1.0 / cap), cap)
        for n in names:
            scale[n] = clamped
    return scale


def clean_name(name: str) -> str:
    """Готовит имя видео для имени кадра: убирает '_' (разделитель полей) и пробелы.

    '_' нельзя оставлять — это разделитель полей в имени <priority>_<name>_frame...;
    пробелы убираем, чтобы имя файла было удобным в shell.
    """
    return name.replace("_", "").replace(" ", "")


# --------------------------------------------------------------------------- #
# move-метрика: форма позы + перемещение по сцене (с компенсацией камеры)
# --------------------------------------------------------------------------- #
def _box_center(box: np.ndarray) -> np.ndarray:
    """Центр bbox xyxy."""
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=np.float32)


def _box_diag(box: np.ndarray) -> float:
    """Диагональ bbox xyxy — характерный размер тела для нормировки перемещения."""
    w = float(box[2] - box[0])
    h = float(box[3] - box[1])
    return (w * w + h * h) ** 0.5 or 1.0


def _estimate_camera_homography(
    prev_gray: np.ndarray, curr_gray: np.ndarray, prev_boxes: list[np.ndarray], cfg: Config
) -> np.ndarray | None:
    """Гомография движения камеры prev→curr по фону, ТОЛЬКО если камера сдвинулась.

    Берёт точки фона (вне bbox людей), гонит по ним разреженный оптический поток
    (Lucas–Kanade) — это дёшево, ORB не нужен. Если медианный сдвиг фона ниже
    CAMERA_STATIC_PX, считаем камеру статичной и возвращаем None (компенсация не
    нужна). Иначе оцениваем гомографию по отслеженным точкам. Так полная гомография
    считается лишь на кадрах, где камера реально движется.
    """
    mask = np.full(prev_gray.shape, 255, dtype=np.uint8)
    for box in prev_boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        mask[max(0, y1) : y2, max(0, x1) : x2] = 0
    pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=FLOW_MAX_POINTS,
        qualityLevel=FLOW_QUALITY,
        minDistance=FLOW_MIN_DISTANCE,
        mask=mask,
    )
    if pts is None or len(pts) < cfg.min_matches:
        return None  # фона мало для оценки → считаем статичной
    nxt, status, _err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None)
    if nxt is None:
        return None
    ok = status.ravel() == 1
    good_prev = pts[ok].reshape(-1, 2)
    good_nxt = nxt[ok].reshape(-1, 2)
    if len(good_prev) < cfg.min_matches:
        return None
    median_shift = float(np.median(np.linalg.norm(good_nxt - good_prev, axis=1)))
    if median_shift < CAMERA_STATIC_PX:
        return None  # камера статична — компенсация не нужна
    H, _ = cv2.findHomography(good_prev, good_nxt, cv2.RANSAC, cfg.ransac_threshold)
    return H


def score_frame_move(
    results: list,
    prev_gray: np.ndarray | None,
    prev_boxes: list[np.ndarray],
    prev_poses: list[np.ndarray],
    prev_centroids: list[np.ndarray],
    curr_gray: np.ndarray,
    cfg: Config,
) -> tuple[float, float, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """vis (occlusion) + move = изменение формы позы + перемещение по сцене.

    Перемещение центроида нормируется на размер bbox (единицы тела) — сопоставимо
    между видео. Движение камеры компенсируется гомографией по фону, которая
    считается ТОЛЬКО когда камера реально движется. Люди сопоставляются по IoU
    (без трекера). Возвращает (vis, move, curr_boxes, curr_poses, curr_centroids) —
    *_curr идут в prev_* для следующего кадра.
    """
    vis_contribs: list[float] = []
    curr_boxes: list[np.ndarray] = []
    curr_poses: list[np.ndarray] = []
    curr_centroids: list[np.ndarray] = []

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
            curr_centroids.append(_box_center(box))
            if confs is not None:
                vis_person = _vis_contrib(confs[i], cfg.visibility_threshold)
                if vis_person > 0:
                    vis_contribs.append(vis_person)

    move_contribs: list[float] = []
    if prev_boxes and prev_gray is not None:
        cam_h = _estimate_camera_homography(prev_gray, curr_gray, prev_boxes, cfg)
        matching = associate_by_iou(prev_boxes, curr_boxes, cfg.iou_threshold)
        for ci, pi in matching.items():
            # форма: изменение bbox-нормированной позы (взмахи/наклоны на месте)
            shape = float(np.mean(np.linalg.norm(curr_poses[ci] - prev_poses[pi], axis=1)))
            # перемещение: сдвиг центроида, компенсированный движением камеры, в долях тела
            prev_c = prev_centroids[pi]
            if cam_h is not None:
                prev_c = cv2.perspectiveTransform(prev_c.reshape(1, 1, 2), cam_h).reshape(2)
            disp = float(np.linalg.norm(curr_centroids[ci] - prev_c))
            translate = disp / _box_diag(curr_boxes[ci])
            move_contribs.append(
                (MOVE_SHAPE_WEIGHT * shape + MOVE_TRANSLATE_WEIGHT * translate) * MOVE_SCALE
            )

    vis = aggregate_crowd(vis_contribs, cfg.crowd_alpha)
    move = aggregate_crowd(move_contribs, cfg.crowd_alpha)
    return vis, move, curr_boxes, curr_poses, curr_centroids


# --------------------------------------------------------------------------- #
# Этап 1: скоринг видео (в дочернем процессе)
# --------------------------------------------------------------------------- #
def _score_video_pose(name: str, path: str, model, cfg: Config, fps_scale: float) -> dict:
    """Прогон одного видео по pose-пути → сырые vis/move отобранных кадров.

    Отбор кадров (какие взять) идёт на ЛОКАЛЬНОЙ нормировке — порядок монотонен, от
    батча не зависит. Групповой множитель fps_scale влияет только на target_count
    (сколько кадров взять). Возвращает сырые vis/move отобранных кадров — глобальная
    нормировка для priority будет позже, на этапе 2.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise RuntimeError(f"Видео не содержит кадров: {path}")
        min_interval_frames = int(cfg.min_interval_sec * fps)

        vis_scores: dict[int, float] = {}
        move_scores: dict[int, float] = {}
        prev_boxes: list = []
        prev_poses: list = []
        prev_centroids: list = []
        prev_gray: np.ndarray | None = None
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % cfg.process_every_n != 0:
                frame_count += 1
                continue
            # inference_size задаёт РЕАЛЬНОЕ разрешение инференса через imgsz YOLO
            # (h, w), без промежуточного cv2.resize: подаём оригинальный кадр, YOLO
            # сам делает letterbox (как и в framesel.process_video).
            results = model.predict(
                frame, imgsz=(cfg.inference_size[1], cfg.inference_size[0]), verbose=False
            )
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # для детекции движения камеры
            vis, move, prev_boxes, prev_poses, prev_centroids = score_frame_move(
                results, prev_gray, prev_boxes, prev_poses, prev_centroids, curr_gray, cfg
            )
            prev_gray = curr_gray
            vis_scores[frame_count] = vis
            move_scores[frame_count] = move
            frame_count += 1
    finally:
        cap.release()

    if not vis_scores:
        raise RuntimeError(f"{name}: ни одного кадра с людьми (YOLO ничего не нашёл)")

    # Локальный отбор: нормировка нужна только для упорядочивания внутри видео.
    total_local = normalize_scores(vis_scores, move_scores, cfg.vis_weight, cfg.move_weight)
    # target_count считается от всех кадров видео. При fps_scale>1 (короткие группы)
    # или process_every_n>1 он может превысить число заскоренных кадров — тогда
    # select_threshold отдаёт минимальный порог (= все доступные кадры), то есть
    # множитель короткой группы упирается в физический потолок «кадры с людьми».
    target_count = max(int((total_frames / fps) * cfg.target_fps * fps_scale), 1)
    threshold = select_threshold(total_local, target_count, min_interval_frames)
    wanted = selected_indices(total_local, threshold, min_interval_frames)

    selected = [(idx, vis_scores[idx], move_scores[idx]) for idx in wanted]
    return {
        "name": name,
        "path": path,
        "fps": fps,
        "total_frames": total_frames,
        "fps_scale": fps_scale,
        "selected": selected,  # [(frame_idx, vis_raw, move_raw)]
    }


def _score_one(task: tuple) -> tuple[str, bool, dict | None, str]:
    """Воркер этапа 1: своя модель, свои потоки. Ошибка одного видео не валит батч."""
    name, path, cfg, fps_scale, threads = task
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    set_seed(cfg.seed)
    try:
        model = YOLO(cfg.model_path)
        result = _score_video_pose(name, path, model, cfg, fps_scale)
        return (name, True, result, "")
    except Exception as exc:  # noqa: BLE001 — одно битое видео не роняет экспорт
        return (name, False, None, str(exc))


# --------------------------------------------------------------------------- #
# Этап 2: глобальный ранг + раскладка
# --------------------------------------------------------------------------- #
def global_rank(results: list[dict], vis_weight: float, move_weight: float) -> list[dict]:
    """Глобальная нормировка vis/move по всему пулу → total → priority (ранг).

    Нормировка общая для всех отобранных кадров всех видео — это и есть честная
    межвидеовая шкала. Сортировка по total убыв.; при равенстве — стабильно по
    (имя, индекс кадра), чтобы ранг не зависел от порядка завершения процессов.
    Возвращает список записей с полями name/idx/total/priority, отсортированный по
    priority (0 = самый интересный).
    """
    pool: list[dict] = []
    for r in results:
        for idx, vis, move in r["selected"]:
            pool.append({"name": r["name"], "idx": idx, "vis": vis, "move": move})
    if not pool:
        return []

    vis_vals = [p["vis"] for p in pool]
    move_vals = [p["move"] for p in pool]
    vis_min, vis_max = min(vis_vals), max(vis_vals)
    move_min, move_max = min(move_vals), max(move_vals)
    vis_range = (vis_max - vis_min) or 1.0
    move_range = (move_max - move_min) or 1.0

    w_total = vis_weight + move_weight
    vw = vis_weight / w_total
    mw = move_weight / w_total
    for p in pool:
        vis_norm = (p["vis"] - vis_min) / vis_range * 100
        move_norm = (p["move"] - move_min) / move_range * 100
        p["total"] = vw * vis_norm + mw * move_norm

    pool.sort(key=lambda p: (-p["total"], p["name"], p["idx"]))
    for rank, p in enumerate(pool):
        p["priority"] = rank
    return pool


def _save_one(task: tuple) -> tuple[str, int, str]:
    """Воркер этапа 2: пишет кадры одного видео в общую папку с финальными именами."""
    name, path, idx_to_priority, output_dir = task
    clean = clean_name(name)
    wanted = set(idx_to_priority)
    max_idx = max(wanted)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return (name, 0, f"не удалось открыть {path}")
    saved = 0
    try:
        idx = 0
        while idx <= max_idx:
            ret, frame = cap.read()
            if not ret:
                break
            if idx in wanted:
                priority = idx_to_priority[idx]
                fname = f"{priority:0{PRIORITY_WIDTH}d}_{clean}_frame{idx:0{FRAME_WIDTH}d}.jpg"
                cv2.imwrite(os.path.join(output_dir, fname), frame)
                saved += 1
            idx += 1
    finally:
        cap.release()
    return (name, saved, "")


# --------------------------------------------------------------------------- #
# Воркеры / оркестрация
# --------------------------------------------------------------------------- #
def auto_workers(n_videos: int) -> int:
    """Консервативная оценка числа воркеров (как в batch.py): по ядрам, на GPU — по VRAM."""
    cores = os.cpu_count() or 1
    try:
        import torch

        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info()
            free_gb = free / 1024**3
            by_vram = max(1, int(free_gb * VRAM_HEADROOM / PER_WORKER_VRAM_GB))
            return max(1, min(n_videos, by_vram, cores))
    except Exception:  # noqa: BLE001 — нет torch/cuda → падать на CPU-оценку
        pass
    return max(1, min(n_videos, (cores // 4) or 1))


def run_export(
    paths: dict[str, str],
    scale: dict[str, float],
    cfg: Config,
    output_dir: str,
    workers: int,
) -> dict:
    """Полный прогон: параллельный скоринг → глобальный ранг → параллельная раскладка."""
    os.makedirs(output_dir, exist_ok=True)
    names = list(paths)
    threads = max(1, (os.cpu_count() or 1) // workers)
    ctx = mp.get_context("spawn")  # spawn обязателен для CUDA в дочерних процессах

    # --- Этап 1: скоринг ---
    logger.info(
        "Этап 1/2: скоринг %d видео (%d воркеров × %d потоков)", len(names), workers, threads
    )
    results: list[dict] = []
    failures: list[tuple[str, str]] = []
    tasks = [(n, paths[n], cfg, scale[n], threads) for n in names]
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for name, ok, result, err in ex.map(_score_one, tasks):
            if ok and result is not None:
                logger.info(
                    "  OK %s: отобрано %d кадров (×%.2f fps)",
                    name,
                    len(result["selected"]),
                    result["fps_scale"],
                )
                results.append(result)
            else:
                logger.error("  ОШИБКА %s: %s", name, err)
                failures.append((name, err))

    # --- Глобальный ранг ---
    ranked = global_rank(results, cfg.vis_weight, cfg.move_weight)
    logger.info("Глобальный ранг: %d кадров в пуле", len(ranked))

    # name → {frame_idx: priority}
    by_video: dict[str, dict[int, int]] = {}
    for p in ranked:
        by_video.setdefault(p["name"], {})[p["idx"]] = p["priority"]

    # --- Этап 2: раскладка ---
    logger.info("Этап 2/2: сохранение кадров в %s", output_dir)
    save_tasks = [(n, paths[n], by_video[n], output_dir) for n in by_video]
    total_saved = 0
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for name, saved, err in ex.map(_save_one, save_tasks):
            if err:
                logger.error("  ОШИБКА сохранения %s: %s", name, err)
            else:
                total_saved += saved

    # --- Манифест ---
    manifest = {
        "output_dir": output_dir,
        "videos_processed": len(results),
        "videos_failed": [{"video": n, "error": e} for n, e in failures],
        "frames_saved": total_saved,
        "frames": [
            {
                "priority": p["priority"],
                "video": p["name"],
                "frame": p["idx"],
                "total_score": round(p["total"], 4),
            }
            for p in ranked
        ],
        "fps_scale": scale,
        "config": {
            "target_fps": cfg.target_fps,
            "min_interval_sec": cfg.min_interval_sec,
            "vis_weight": cfg.vis_weight,
            "move_weight": cfg.move_weight,
            "crowd_alpha": cfg.crowd_alpha,
            "iou_threshold": cfg.iou_threshold,
            "move_algo": cfg.move_algo,
            "select_mode": cfg.select_mode,
            "seed": cfg.seed,
        },
    }
    with open(os.path.join(output_dir, "export_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        description="Глобальный экспорт кадров для разметки (по группам из groups.yaml)"
    )
    parser.add_argument("--groups", required=True, help="путь к groups.yaml")
    parser.add_argument(
        "--search-dir",
        action="append",
        dest="search_dirs",
        help=f"каталог поиска видео (можно несколько; default: {DEFAULT_SEARCH_DIRS})",
    )
    parser.add_argument(
        "--ext",
        action="append",
        dest="exts",
        help=f"расширение видео без точки, без учёта регистра (default: {DEFAULT_EXTS})",
    )
    parser.add_argument("--output-dir", default="export_frames", help="общая папка для кадров")
    parser.add_argument("--workers", default="auto", help="число процессов или 'auto'")
    parser.add_argument(
        "--balance-strength",
        type=float,
        default=DEFAULT_STRENGTH,
        help=f"сила выравнивания по длине группы: 0 — выкл (default: {DEFAULT_STRENGTH})",
    )
    parser.add_argument(
        "--balance-cap",
        type=float,
        default=DEFAULT_CAP,
        help=f"потолок множителя (и пол 1/cap) (default: {DEFAULT_CAP})",
    )
    args = parser.parse_args()

    search_dirs = args.search_dirs or DEFAULT_SEARCH_DIRS
    exts = args.exts or DEFAULT_EXTS

    cfg = load_config()
    # "auto" → конкретные веса по железу один раз в родителе (как в batch.py),
    # чтобы воркеры получили уже развёрнутый путь, а не сентинел.
    cfg.model_path = resolve_model_path(cfg.model_path)
    cfg.move_algo = "pose"  # режим требует pose (см. модульный docstring)
    cfg.select_mode = "threshold"  # глобальный ранг строится по score
    set_seed(cfg.seed)

    groups = parse_groups_file(args.groups)
    names = [n for vids in groups.values() for n in vids]
    logger.info("Групп: %d, видео в группах: %d", len(groups), len(names))

    paths = resolve_video_paths(names, search_dirs, exts)
    durations = {n: video_duration_sec(paths[n]) for n in names}
    scale = compute_group_multipliers(groups, durations, args.balance_strength, args.balance_cap)

    if args.workers == "auto":
        workers = auto_workers(len(names))
    else:
        try:
            workers = max(1, int(args.workers))
        except ValueError:
            parser.error(f"--workers: ожидается число или 'auto', получено {args.workers!r}")
    workers = min(workers, len(names))
    logger.info("Воркеров: %d", workers)

    manifest = run_export(paths, scale, cfg, args.output_dir, workers)
    logger.info(
        "Готово: сохранено %d кадров из %d видео (%d с ошибкой). Папка: %s",
        manifest["frames_saved"],
        manifest["videos_processed"],
        len(manifest["videos_failed"]),
        args.output_dir,
    )


if __name__ == "__main__":
    main()

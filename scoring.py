"""Скоринг кадра: единая move-метрика (форма позы + перемещение) и vis (occlusion).

score_frame_move — общая метрика для видео (framesel.process_video, video.py) и фото
(photos.py). Свёртка вкладов людей — aggregate_crowd; геометрия — bbox_normalize, iou,
associate_by_iou; компенсация движения камеры — estimate_camera_homography.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from ultralytics.engine.results import Results

    from framesel import Config

# Параметры move-метрики (форма позы + перемещение по сцене) и детекции движения камеры.
FLOW_MAX_POINTS = 200  # точек фона для оптического потока (детекция движения камеры)
FLOW_QUALITY = 0.01  # порог качества углов goodFeaturesToTrack
FLOW_MIN_DISTANCE = 8  # мин. расстояние между точками потока, px
CAMERA_STATIC_PX = 1.5  # медианный сдвиг фона ниже порога → камера статична (гомография не нужна)
MOVE_SHAPE_WEIGHT = 1.0  # вклад изменения формы позы (взмахи, наклоны на месте)
MOVE_TRANSLATE_WEIGHT = 1.0  # вклад перемещения по сцене (в единицах размера тела)
MOVE_SCALE = 1000.0  # общий масштаб move (перед нормировкой не влияет на отбор/ранг)


def aggregate_crowd(per_person: list[float], alpha: float) -> float:
    """Сворачивает вклады отдельных людей в один score кадра сублинейно: sum / N**alpha.

    Управляет «перекосом по числу людей» одним показателем:
    - alpha = 0   → чистая сумма: больше людей → линейно выше (кадр выигрывает за счёт толпы);
    - alpha = 1   → среднее: число людей не влияет вовсе;
    - alpha = 0.5 → между ними (дефолт): больше людей → выше, но с убывающей отдачей.

    Пустой список → 0.0 (нет людей/совпадений — нечего агрегировать). N — длина
    списка вкладывающихся людей: для vis это люди с перекрытием, для move —
    сопоставленные с предыдущим кадром.
    """
    n = len(per_person)
    if n == 0:
        return 0.0
    return sum(per_person) / (n**alpha)


def _vis_contrib(conf_row: np.ndarray, visibility_threshold: float) -> float:
    """Occlusion-штраф одного человека: сумма по точкам ниже порога confidence.

    Чем сильнее точка перекрыта (ниже conf), тем больше вклад.
    """
    penalty = 0.0
    for conf in conf_row:
        if conf < visibility_threshold:
            penalty += (visibility_threshold - float(conf)) * 2.0
    return penalty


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


def _box_center(box: np.ndarray) -> np.ndarray:
    """Центр bbox xyxy."""
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=np.float32)


def _box_diag(box: np.ndarray) -> float:
    """Диагональ bbox xyxy — характерный размер тела для нормировки перемещения."""
    w = float(box[2] - box[0])
    h = float(box[3] - box[1])
    return (w * w + h * h) ** 0.5 or 1.0


def estimate_camera_homography(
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
    results: list[Results],
    prev_gray: np.ndarray | None,
    prev_boxes: list[np.ndarray],
    prev_poses: list[np.ndarray],
    prev_centroids: list[np.ndarray],
    curr_gray: np.ndarray | None,
    cfg: Config,
    include_translation: bool = True,
) -> tuple[float, float, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """vis (occlusion) + move = изменение формы позы [+ перемещение по сцене].

    Единая move-метрика. Форма — изменение bbox-нормированной позы. При
    include_translation=True добавляется перемещение центроида, нормированное на
    размер bbox (единицы тела → сопоставимо между видео), с компенсацией движения
    камеры (estimate_camera_homography, гомография только при реальном движении).
    Для фото и diversity include_translation=False — перемещение/камера между
    дискретными кадрами неприменимы, остаётся только форма (бывший pose).

    Люди сопоставляются по IoU (без трекера). Возвращает
    (vis, move, curr_boxes, curr_poses, curr_centroids) — *_curr идут в prev_* далее.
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
    if prev_boxes:
        cam_h = None
        if include_translation and prev_gray is not None and curr_gray is not None:
            cam_h = estimate_camera_homography(prev_gray, curr_gray, prev_boxes, cfg)
        matching = associate_by_iou(prev_boxes, curr_boxes, cfg.iou_threshold)
        for ci, pi in matching.items():
            shape = float(np.mean(np.linalg.norm(curr_poses[ci] - prev_poses[pi], axis=1)))
            contrib = MOVE_SHAPE_WEIGHT * shape
            if include_translation:
                prev_c = prev_centroids[pi]
                if cam_h is not None:
                    prev_c = cv2.perspectiveTransform(prev_c.reshape(1, 1, 2), cam_h).reshape(2)
                disp = float(np.linalg.norm(curr_centroids[ci] - prev_c))
                contrib += MOVE_TRANSLATE_WEIGHT * (disp / _box_diag(curr_boxes[ci]))
            move_contribs.append(contrib * MOVE_SCALE)

    vis_score = aggregate_crowd(vis_contribs, cfg.crowd_alpha)
    move_score = aggregate_crowd(move_contribs, cfg.crowd_alpha)
    return vis_score, move_score, curr_boxes, curr_poses, curr_centroids

"""Отбор кадров: по порогу score (threshold) и по разнообразию поз (diversity).

normalize_scores → total из vis/move; select_threshold/select_frames + selected_indices —
пороговый путь; pose_distance/match_poses/frame_distance/select_diverse — farthest-point
по разнообразию. frames_target_count — целевое число кадров для папки.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from scoring import aggregate_crowd

if TYPE_CHECKING:
    from framesel import Config


def frames_target_count(n_total: int, frames_keep: float) -> int:
    """Сколько кадров оставить из папки (покадрово, без выдуманного fps).

    frames_keep >= 1  → абсолютное число кадров (округляется, ограничивается n_total);
    0 < frames_keep < 1 → доля от всех кадров. Результат всегда в [1, n_total].
    """
    target = int(frames_keep) if frames_keep >= 1 else int(n_total * frames_keep)
    return max(1, min(target, n_total))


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

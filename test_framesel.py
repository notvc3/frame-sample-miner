"""
Автотесты для framesel.py.

Запуск:
  pytest test_framesel.py        # все тесты
  pytest test_framesel.py -v     # подробный вывод

Тесты не требуют torch/ultralytics: тяжёлые импорты в framesel ленивые,
поэтому проверяется чистая логика отбора, конфиг и хеширование.
"""

import argparse
import hashlib

import cv2
import numpy as np
import pytest

from framesel import (
    Config,
    VideoProcessingError,
    _vis_contrib,
    add_settings_args,
    aggregate_crowd,
    apply_settings_args,
    associate_by_iou,
    bbox_normalize,
    compute_homography,
    file_sha256,
    frame_distance,
    frames_target_count,
    iou,
    load_config,
    match_poses,
    normalize_scores,
    pose_distance,
    process_video,
    resolve_model_path,
    resolve_move_algo,
    resolve_select_mode,
    save_frames,
    save_image_frames,
    score_frame,
    select_diverse,
    select_frames,
    select_threshold,
    selected_indices,
    validate_crowd_alpha,
    validate_frames_args,
    validate_move_algo,
    validate_select_mode,
    validate_weights,
)

# ---- normalize_scores ----


def test_normalize_scores_basic():
    """Дефолтные веса 0.5/0.5 — взвешенное среднее нормированных критериев."""
    vis = {0: 10.0, 1: 20.0}
    move = {0: 5.0, 1: 15.0}
    result = normalize_scores(vis, move)

    assert len(result) == 2
    assert 0 in result and 1 in result
    # vis=10 → 0, vis=20 → 100; move=5 → 0, move=15 → 100
    # total при 0.5/0.5: кадр 0 = 0, кадр 1 = 0.5*100 + 0.5*100 = 100
    assert result[0] == 0.0
    assert result[1] == 100.0


def test_normalize_scores_single_frame():
    """Один кадр — range = 0, деления на ноль быть не должно."""
    vis = {0: 42.0}
    move = {0: 7.0}
    result = normalize_scores(vis, move)

    assert len(result) == 1
    assert result[0] == 0.0  # (42-42)/1*100 + (7-7)/1*100 = 0


def test_normalize_scores_all_equal():
    """Все значения одинаковые — результат везде 0."""
    vis = {0: 5.0, 1: 5.0, 2: 5.0}
    move = {0: 3.0, 1: 3.0, 2: 3.0}
    result = normalize_scores(vis, move)

    assert all(v == 0.0 for v in result.values())


def test_normalize_scores_weighted():
    """Асимметричные веса смещают total к более тяжёлому критерию."""
    vis = {0: 0.0, 1: 5.0, 2: 10.0}  # норм: 0, 50, 100
    move = {0: 0.0, 1: 10.0, 2: 10.0}  # норм: 0, 100, 100

    # кадр 1: vis_norm=50, move_norm=100
    assert normalize_scores(vis, move, 0.5, 0.5)[1] == 75.0
    assert normalize_scores(vis, move, 1.0, 0.0)[1] == 50.0  # только visibility
    assert normalize_scores(vis, move, 0.0, 1.0)[1] == 100.0  # только movement
    assert normalize_scores(vis, move, 0.8, 0.2)[1] == pytest.approx(60.0)


def test_normalize_scores_ratio_equivalence():
    """Важно только соотношение весов: 0.7/0.3 == 7/3 == 70/30."""
    vis = {0: 1.0, 1: 5.0, 2: 3.0}
    move = {0: 2.0, 1: 1.0, 2: 8.0}

    a = normalize_scores(vis, move, 0.7, 0.3)
    b = normalize_scores(vis, move, 7.0, 3.0)
    c = normalize_scores(vis, move, 70.0, 30.0)
    for idx in vis:
        assert a[idx] == pytest.approx(b[idx])
        assert a[idx] == pytest.approx(c[idx])


def test_validate_weights():
    """Доли должны быть конечны, неотрицательны и в сумме положительны."""
    validate_weights(0.5, 0.5)  # ок — не бросает
    validate_weights(1.0, 0.0)  # ок — один критерий выключен
    with pytest.raises(ValueError):
        validate_weights(-0.1, 0.5)
    with pytest.raises(ValueError):
        validate_weights(0.0, 0.0)
    with pytest.raises(ValueError):
        validate_weights(float("nan"), 0.5)
    with pytest.raises(ValueError):
        validate_weights(float("inf"), 0.5)


def test_score_frame_returns_triple():
    """Контракт score_frame — ровно 3 значения (vis, move, landmarks).

    Пустой results не заходит в цикл, поэтому torch/YOLO не нужен. Тест фиксирует
    арность, на которую завязана распаковка в process_video.
    """
    result = score_frame([], None, 100, 100, {}, Config())
    assert result == (0.0, 0.0, {})


# ---- aggregate_crowd (свёртка по числу людей) ----


def test_aggregate_crowd_endpoints():
    """alpha=0 → сумма, alpha=1 → среднее, alpha=0.5 → между (деление на sqrt(N))."""
    vals = [10.0, 10.0, 10.0, 10.0]  # 4 человека по 10
    assert aggregate_crowd(vals, 0.0) == 40.0  # сумма
    assert aggregate_crowd(vals, 1.0) == 10.0  # среднее
    assert aggregate_crowd(vals, 0.5) == pytest.approx(20.0)  # 40 / sqrt(4)


def test_aggregate_crowd_monotonic_in_count():
    """При 0<alpha<1 больше людей → выше score, но сублинейно (не линейно)."""
    one = aggregate_crowd([10.0], 0.5)
    four = aggregate_crowd([10.0] * 4, 0.5)
    assert four > one  # толпа ценится выше одиночки
    assert four < 4 * one  # но не в 4 раза (сублинейно)


def test_vis_contrib_penalizes_below_threshold():
    """Occlusion-штраф: точки ниже порога дают (порог-conf)*2, остальные — 0."""
    assert _vis_contrib([0.5, 0.9], 0.5) == 0.0  # на пороге и выше — без штрафа
    assert _vis_contrib([0.3, 0.4], 0.5) == pytest.approx((0.2 + 0.1) * 2)  # 0.6
    assert _vis_contrib([], 0.5) == 0.0


def test_aggregate_crowd_empty_and_single():
    """Пустой список → 0.0; один человек → его значение (N**alpha = 1)."""
    assert aggregate_crowd([], 0.5) == 0.0
    assert aggregate_crowd([7.0], 0.5) == 7.0


def test_validate_crowd_alpha():
    """alpha должен быть конечным и неотрицательным."""
    validate_crowd_alpha(0.0)  # ок — сумма
    validate_crowd_alpha(0.5)  # ок — между
    validate_crowd_alpha(1.0)  # ок — среднее
    with pytest.raises(ValueError):
        validate_crowd_alpha(-0.1)
    with pytest.raises(ValueError):
        validate_crowd_alpha(float("nan"))
    with pytest.raises(ValueError):
        validate_crowd_alpha(float("inf"))


# ---- move_algo=pose: bbox-нормировка, IoU, ассоциация ----


def test_bbox_normalize_basic():
    """Точки переводятся в доли внутри бокса: углы → 0 и 1, центр → 0.5."""
    box = np.array([10.0, 20.0, 30.0, 60.0])  # w=20, h=40
    kpts = np.array([[10.0, 20.0], [30.0, 60.0], [20.0, 40.0]])  # угол, угол, центр
    out = bbox_normalize(kpts, box)
    assert out == pytest.approx(np.array([[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]]))


def test_bbox_normalize_invariant_to_pan_zoom():
    """Поза не меняется, если бокс и точки масштабируются/сдвигаются вместе (камера)."""
    box1 = np.array([0.0, 0.0, 10.0, 10.0])
    kpts1 = np.array([[2.0, 3.0], [8.0, 9.0]])
    # «приблизили и сдвинули» камеру: ×2 и +5 и для бокса, и для точек
    box2 = box1 * 2 + 5
    kpts2 = kpts1 * 2 + 5
    assert bbox_normalize(kpts1, box1) == pytest.approx(bbox_normalize(kpts2, box2))


def test_bbox_normalize_degenerate_box_no_nan():
    """Вырожденный бокс (нулевая сторона) не должен давать inf/nan."""
    box = np.array([5.0, 5.0, 5.0, 25.0])  # ширина 0
    out = bbox_normalize(np.array([[5.0, 15.0]]), box)
    assert np.isfinite(out).all()


def test_iou_identical_disjoint_partial():
    """IoU: одинаковые → 1, непересекающиеся → 0, частичное перекрытие — между."""
    a = np.array([0.0, 0.0, 10.0, 10.0])
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, np.array([20.0, 20.0, 30.0, 30.0])) == 0.0
    # перекрытие 5x10=50, объединение 100+100-50=150
    half = np.array([5.0, 0.0, 15.0, 10.0])
    assert iou(a, half) == pytest.approx(50.0 / 150.0)


def test_associate_by_iou_greedy_and_threshold():
    """Сопоставление берёт лучшие пары по IoU, каждого — один раз; слабые пары отбрасывает."""
    prev = [np.array([0.0, 0.0, 10.0, 10.0]), np.array([100.0, 100.0, 110.0, 110.0])]
    curr = [
        np.array([101.0, 100.0, 111.0, 110.0]),  # близко к prev[1]
        np.array([1.0, 0.0, 11.0, 10.0]),  # близко к prev[0]
        np.array([500.0, 500.0, 510.0, 510.0]),  # ни к кому
    ]
    matching = associate_by_iou(prev, curr, iou_threshold=0.3)
    assert matching == {0: 1, 1: 0}  # curr[2] не сопоставлен (нет пары выше порога)


def test_associate_by_iou_empty_prev():
    """Нет предыдущих боксов → пустое сопоставление (первый кадр)."""
    assert associate_by_iou([], [np.array([0.0, 0.0, 1.0, 1.0])], 0.3) == {}


def test_validate_move_algo():
    """move_algo — только из известного множества."""
    validate_move_algo("auto")
    validate_move_algo("orb")
    validate_move_algo("pose")
    with pytest.raises(ValueError):
        validate_move_algo("magic")


# ---- diversity: расстояние между кадрами и farthest-point отбор ----


def test_pose_distance_zero_and_positive():
    """Одинаковые позы → 0; иначе среднее L2 по точкам."""
    a = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert pose_distance(a, a) == 0.0
    b = np.array([[0.0, 0.0], [1.0, 0.0]])  # вторая точка на 1 ниже
    assert pose_distance(a, b) == pytest.approx(0.5)  # (0 + 1) / 2


def test_match_poses_greedy_one_to_one():
    """Сопоставляются ближайшие пары, каждая поза — не более одного раза."""
    a = [np.array([[0.0, 0.0]]), np.array([[10.0, 0.0]])]
    b = [np.array([[10.1, 0.0]]), np.array([[0.1, 0.0]])]
    assert sorted(match_poses(a, b)) == [(0, 1), (1, 0)]


def test_match_poses_uneven_counts():
    """Разное число людей: лишние остаются без пары."""
    a = [np.array([[0.0, 0.0]])]
    b = [np.array([[0.0, 0.0]]), np.array([[5.0, 0.0]])]
    assert match_poses(a, b) == [(0, 0)]


def test_frame_distance_identical_and_empty():
    """Идентичные наборы поз → 0; два пустых кадра → 0."""
    cfg = Config()
    poses = [np.array([[0.0, 0.0], [1.0, 1.0]])]
    assert frame_distance(poses, [p.copy() for p in poses], cfg) == 0.0
    assert frame_distance([], [], cfg) == 0.0


def test_frame_distance_unmatched_penalty():
    """Непарный человек добавляет diversity_unmatched_penalty (alpha=0 → сумма)."""
    cfg = Config(diversity_unmatched_penalty=0.5, crowd_alpha=0.0)
    a = [np.array([[0.0, 0.0]])]
    b = [np.array([[0.0, 0.0]]), np.array([[9.0, 9.0]])]
    # пара a0↔b0 (d=0) + 1 непарный (штраф 0.5) → сумма 0.5
    assert frame_distance(a, b, cfg) == pytest.approx(0.5)


def test_select_diverse_picks_distinct_frames():
    """Farthest-point: сид по vis, затем самые непохожие; почти-дубль отбрасывается."""
    cfg = Config(crowd_alpha=0.0, diversity_unmatched_penalty=0.5)
    stand = np.array([[0.0, 0.0], [0.0, 1.0]])
    stand_dup = np.array([[0.01, 0.0], [0.0, 1.0]])  # почти как stand
    bend = np.array([[1.0, 0.0], [0.0, 1.0]])
    sit = np.array([[0.0, 0.0], [1.0, 1.0]])
    frame_poses = {0: [stand], 1: [stand_dup], 2: [bend], 3: [sit]}
    vis = {0: 10.0, 1: 0.0, 2: 0.0, 3: 0.0}  # сид = кадр 0

    picked = select_diverse(frame_poses, vis, target_count=3, min_interval_frames=0, cfg=cfg)
    assert picked == [0, 2, 3]  # дубль (1) отброшен в пользу разных поз


def test_select_diverse_respects_min_interval():
    """Соблюдается мин. интервал по индексу кадра (farthest-point на «линии»)."""
    cfg = Config()
    frame_poses = {i: [np.array([[float(i), 0.0]])] for i in range(5)}
    vis = {i: 0.0 for i in range(5)}
    vis[0] = 10.0  # сид = 0
    picked = select_diverse(frame_poses, vis, target_count=5, min_interval_frames=2, cfg=cfg)
    assert picked == [0, 2, 4]


def test_select_diverse_empty():
    """Нет кадров → пустой результат."""
    assert select_diverse({}, {}, target_count=3, min_interval_frames=0, cfg=Config()) == []


def test_validate_select_mode():
    """select_mode — только из известного множества."""
    for mode in ("auto", "threshold", "diversity"):
        validate_select_mode(mode)
    with pytest.raises(ValueError):
        validate_select_mode("nope")


def test_resolve_select_mode_auto_video_is_threshold():
    """Видео: auto всегда → threshold (для разреженного переключается move_algo, не режим)."""
    assert resolve_select_mode("auto") == "threshold"
    assert resolve_select_mode("threshold") == "threshold"  # явное не трогаем
    assert resolve_select_mode("diversity") == "diversity"


def test_resolve_move_algo():
    """auto на видео: плотный интервал → orb, разреженный → pose; папка → всегда pose."""
    assert resolve_move_algo("auto", 0.04) == "orb"  # <= MAX_SAMPLE_INTERVAL_SEC
    assert resolve_move_algo("auto", 1.0) == "pose"  # > MAX_SAMPLE_INTERVAL_SEC
    assert resolve_move_algo("auto", 0.04, is_frames_dir=True) == "pose"  # папка — всегда pose
    assert resolve_move_algo("orb", 1.0) == "orb"  # явное не трогаем (даже на разреженном)
    assert resolve_move_algo("pose", 0.04) == "pose"


def test_resolve_model_path_explicit_untouched():
    """Явный путь к весам возвращается как есть — авто-выбор его не трогает."""
    assert resolve_model_path("custom.pt") == "custom.pt"
    assert resolve_model_path("yolo26n-pose.pt") == "yolo26n-pose.pt"


def test_resolve_model_path_auto_by_device(monkeypatch):
    """auto → MODEL_GPU при наличии CUDA, иначе MODEL_CPU.

    Тест остаётся torch-free (как и весь CI): вместо monkeypatch по реальному
    torch.cuda (он требует импортировать torch и падает в CI без него) подсовываем
    фейковый модуль torch в sys.modules — resolve_model_path импортирует его.
    """
    import sys
    import types

    import framesel

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert resolve_model_path("auto") == framesel.MODEL_GPU

    fake_torch.cuda.is_available = lambda: False
    assert resolve_model_path("auto") == framesel.MODEL_CPU


def test_resolve_select_mode_frames_dir():
    """Папка картинок: по умолчанию упорядочена → threshold; unrelated → diversity."""
    # интервал тут не важен (для папки auto смотрит на unrelated, а не на интервал)
    assert resolve_select_mode("auto", is_frames_dir=True, unrelated=False) == "threshold"
    assert resolve_select_mode("auto", is_frames_dir=True, unrelated=True) == "diversity"
    # явный режим важнее флага unrelated
    assert resolve_select_mode("threshold", is_frames_dir=True, unrelated=True) == "threshold"


# ---- save_image_frames (вход «папка картинок») ----


def test_save_image_frames_copies_selected(tmp_path):
    """Копируются только отобранные исходные картинки, имена нормализуются."""
    src_dir = tmp_path / "frames"
    src_dir.mkdir()
    files = []
    for i in range(4):
        f = src_dir / f"img_{i}.png"
        f.write_bytes(b"fake-png-" + bytes([i]))  # содержимое не важно — копирование байтовое
        files.append(str(f))

    out = tmp_path / "out"
    saved = save_image_frames(files, wanted=[2, 0], output_dir=str(out))

    assert saved == [0, 2]  # отсортированы
    names = sorted(p.name for p in out.iterdir())
    assert names == ["frame_000000.png", "frame_000002.png"]
    # содержимое сохранено как есть (копия, не перекодирование)
    assert (out / "frame_000002.png").read_bytes() == b"fake-png-" + bytes([2])


def test_frames_target_count_fraction_and_absolute():
    """frames_keep: >=1 — число кадров, 0<x<1 — доля; результат клампится в [1, n]."""
    assert frames_target_count(100, 0.1) == 10  # доля 10%
    assert frames_target_count(100, 0.5) == 50
    assert frames_target_count(100, 30) == 30  # абсолютное число
    assert frames_target_count(100, 500) == 100  # больше, чем есть → все
    assert frames_target_count(100, 0.0001) == 1  # минимум 1, не ноль


def test_validate_frames_args():
    """Доля/число кадров > 0 и конечно; зазор >= 0."""
    validate_frames_args(0.1, 0)
    validate_frames_args(30, 5)
    with pytest.raises(ValueError):
        validate_frames_args(0.0, 0)  # доля 0
    with pytest.raises(ValueError):
        validate_frames_args(-1.0, 0)
    with pytest.raises(ValueError):
        validate_frames_args(float("inf"), 0)
    with pytest.raises(ValueError):
        validate_frames_args(0.1, -1)  # отрицательный зазор


def test_select_threshold_meets_target():
    """Ядро отбора по порогу под явный target_count (общее для видео и папки)."""
    scores = {i: float(i * 10) for i in range(10)}  # 0,10,...,90
    threshold = select_threshold(scores, target_count=2, min_interval_frames=0)
    assert selected_indices(scores, threshold, min_interval_frames=0) == [8, 9]


# ---- общий CLI (framesel + batch) ----


def test_settings_args_roundtrip():
    """Флаги переопределяют cfg; без флага берётся дефолт из cfg."""
    cfg = Config(vis_weight=0.5, move_weight=0.5, target_fps=1.0)
    parser = argparse.ArgumentParser()
    add_settings_args(parser, cfg)

    args = parser.parse_args(["--vis-weight", "0.8", "--move-weight", "0.2"])
    apply_settings_args(cfg, args)
    assert cfg.vis_weight == 0.8
    assert cfg.move_weight == 0.2
    assert cfg.target_fps == 1.0  # без флага — дефолт из cfg


def test_apply_settings_args_validates_weights():
    """apply_settings_args — единая точка валидации весов для обоих входов."""
    cfg = Config()
    parser = argparse.ArgumentParser()
    add_settings_args(parser, cfg)
    args = parser.parse_args(["--vis-weight", "0", "--move-weight", "0"])
    with pytest.raises(ValueError):
        apply_settings_args(cfg, args)


def test_crowd_alpha_flag_roundtrip_and_validation():
    """--crowd-alpha переопределяет cfg и валидируется в той же единой точке."""
    cfg = Config()
    parser = argparse.ArgumentParser()
    add_settings_args(parser, cfg)

    apply_settings_args(cfg, parser.parse_args(["--crowd-alpha", "0.7"]))
    assert cfg.crowd_alpha == 0.7

    with pytest.raises(ValueError):
        apply_settings_args(cfg, parser.parse_args(["--crowd-alpha", "-1"]))


def test_move_algo_flag_roundtrip_and_choices():
    """--move-algo переопределяет cfg; дефолт — auto; неизвестное значение отвергает argparse."""
    assert Config().move_algo == "auto"  # дефолт — авто-выбор по интервалу
    cfg = Config()
    parser = argparse.ArgumentParser()
    add_settings_args(parser, cfg)

    apply_settings_args(cfg, parser.parse_args(["--move-algo", "pose"]))
    assert cfg.move_algo == "pose"

    with pytest.raises(SystemExit):  # choices=MOVE_ALGOS — argparse режет на парсинге
        parser.parse_args(["--move-algo", "magic"])


def test_select_flag_roundtrip_and_choices():
    """--select переопределяет cfg; неизвестный режим отвергает argparse."""
    cfg = Config()
    parser = argparse.ArgumentParser()
    add_settings_args(parser, cfg)

    apply_settings_args(cfg, parser.parse_args(["--select", "diversity"]))
    assert cfg.select_mode == "diversity"

    with pytest.raises(SystemExit):  # choices=SELECT_MODES
        parser.parse_args(["--select", "nope"])


def test_frames_flags_roundtrip_and_validation():
    """--frames-keep/--frames-min-gap/--unrelated применяются и валидируются."""
    cfg = Config()
    parser = argparse.ArgumentParser()
    add_settings_args(parser, cfg)

    apply_settings_args(
        cfg, parser.parse_args(["--frames-keep", "0.25", "--frames-min-gap", "3", "--unrelated"])
    )
    assert cfg.frames_keep == 0.25
    assert cfg.frames_min_gap == 3
    assert cfg.unrelated is True

    with pytest.raises(ValueError):
        apply_settings_args(cfg, parser.parse_args(["--frames-keep", "0"]))


# ---- selected_indices ----


def test_selected_indices_threshold():
    """Отбираются только кадры со score строго выше порога."""
    scores = {0: 10.0, 1: 20.0, 2: 5.0, 3: 30.0}
    assert selected_indices(scores, threshold=15.0, min_interval_frames=0) == [1, 3]


def test_selected_indices_min_interval():
    """При интервале 2 соседние кадры пропускаются: 0 → (1 близко) → 2 → (3 близко)."""
    scores = {0: 100.0, 1: 90.0, 2: 80.0, 3: 70.0}
    assert selected_indices(scores, threshold=0.0, min_interval_frames=2) == [0, 2]


# ---- select_frames ----


def test_select_frames_basic():
    """Три кадра, fps=3 → target=1 кадр → порог между 100 и 200."""
    scores = {0: 0.0, 1: 100.0, 2: 200.0}
    threshold = select_frames(
        scores, fps=3.0, min_interval_frames=0, target_fps=1.0, total_frames=3
    )

    assert 100.0 < threshold <= 201.0


def test_select_frames_min_interval():
    """Интервал 2 кадра — цель в 3 кадра недостижима, возвращается минимальный порог."""
    scores = {0: 200.0, 1: 100.0, 2: 200.0}
    threshold = select_frames(
        scores, fps=1.0, min_interval_frames=2, target_fps=1.0, total_frames=3
    )

    assert threshold > 0.0


def test_select_frames_single_frame():
    """Один кадр: range=0, порог равен его score, и сам кадр отбирается."""
    scores = {0: 50.0}
    threshold = select_frames(
        scores, fps=1.0, min_interval_frames=0, target_fps=1.0, total_frames=1
    )

    assert threshold == 50.0
    assert selected_indices(scores, threshold, min_interval_frames=0) == [0]


def test_select_frames_meets_target():
    """Должно отобраться ровно target_count кадров (а не на один меньше)."""
    scores = {i: float(i * 10) for i in range(10)}  # 0,10,...,90
    # 10 кадров, fps=10, target_fps=2 → target_count = 2
    threshold = select_frames(
        scores, fps=10.0, min_interval_frames=0, target_fps=2.0, total_frames=10
    )
    picked = selected_indices(scores, threshold, min_interval_frames=0)

    assert len(picked) == 2
    assert picked == [8, 9]  # два самых высоких score


def test_select_frames_all_equal_selects_nonempty():
    """При равных score отбор не должен быть пустым."""
    scores = {0: 7.0, 1: 7.0, 2: 7.0}
    threshold = select_frames(
        scores, fps=3.0, min_interval_frames=0, target_fps=1.0, total_frames=3
    )
    picked = selected_indices(scores, threshold, min_interval_frames=0)
    assert picked, "при равных score должен отбираться хотя бы один кадр"


def test_select_frames_lowest_frame_selectable():
    """Кадр с глобально минимальным score должен быть отбираем при цели = все кадры."""
    scores = {0: 10.0, 1: 20.0, 2: 30.0}
    # target = все 3 кадра → порог должен опуститься до минимума и включить кадр 0
    threshold = select_frames(
        scores, fps=1.0, min_interval_frames=0, target_fps=3.0, total_frames=3
    )
    picked = selected_indices(scores, threshold, min_interval_frames=0)
    assert 0 in picked


def test_save_frames_nonempty_on_equal_scores(tmp_path):
    """При равных score save_frames должен сохранить хотя бы один кадр."""
    video_path = tmp_path / "clip.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 5.0, (32, 32))
    if not writer.isOpened():
        pytest.skip("кодек mp4v недоступен в этом окружении")
    for _ in range(5):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()

    scores = {0: 7.0, 1: 7.0, 2: 7.0, 3: 7.0, 4: 7.0}
    threshold = select_frames(
        scores, fps=5.0, min_interval_frames=0, target_fps=1.0, total_frames=5
    )

    cap = cv2.VideoCapture(str(video_path))
    try:
        saved = save_frames(cap, scores, threshold, str(tmp_path / "out"), min_interval_frames=0)
    finally:
        cap.release()

    assert saved, "при равных score должен сохраняться хотя бы один кадр"


# ---- load_config ----


def test_load_config_defaults_when_missing():
    """Нет файла конфига → дефолты Config."""
    cfg = load_config("definitely_nonexistent_config.yaml")
    assert isinstance(cfg, Config)
    assert cfg.target_fps == 1.0
    assert cfg.model_path == "auto"
    assert cfg.seed == 0


def test_load_config_from_file(tmp_path):
    """Значения из YAML переопределяют дефолты, отсутствующие — остаются дефолтными."""
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("model_path: custom.pt\ntarget_fps: 2.5\nseed: 42\n", encoding="utf-8")
    cfg = load_config(str(cfg_file))
    assert cfg.model_path == "custom.pt"
    assert cfg.target_fps == 2.5
    assert cfg.seed == 42
    assert cfg.min_interval_sec == 0.5  # не задано в файле → дефолт


# ---- file_sha256 ----


def test_file_sha256_matches_hashlib(tmp_path):
    """Хеш файла совпадает с эталонным из hashlib."""
    f = tmp_path / "data.bin"
    payload = b"frame sample miner" * 1000
    f.write_bytes(payload)
    assert file_sha256(str(f)) == hashlib.sha256(payload).hexdigest()


def test_file_sha256_missing_returns_none():
    """Нет файла → None (а не исключение)."""
    assert file_sha256("no_such_file.bin") is None


# ---- compute_homography (smoke, без YOLO) ----


def _textured_image(seed: int, shift: int = 0) -> np.ndarray:
    """Текстурированное изображение с фиксированным seed (для детерминизма теста)."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    if shift:
        img = np.roll(img, shift, axis=1)
    return img


def test_compute_homography_smoke():
    """compute_homography отрабатывает на синтетике без YOLO: results=[] → маска не нужна."""
    cfg = Config()
    orb = cv2.ORB_create(nfeatures=cfg.orb_features)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    frame0 = _textured_image(seed=1)
    h0, kp0, des0 = compute_homography(frame0, [], orb, bf, None, None, cfg)
    assert h0 is None  # первый кадр — предыдущего нет, гомографии нет
    assert des0 is not None  # признаки на текстуре найдены

    frame1 = _textured_image(seed=1, shift=5)
    h1, kp1, des1 = compute_homography(frame1, [], orb, bf, kp0, des0, cfg)
    assert des1 is not None  # вызов со «вторым» кадром не падает и даёт дескрипторы


# ---- детерминизм пайплайна ----


def test_pipeline_deterministic():
    """Одинаковый вход → одинаковый выход на всей цепочке normalize→select→indices."""
    vis = {0: 1.0, 1: 5.0, 2: 3.0, 3: 9.0}
    move = {0: 2.0, 1: 1.0, 2: 8.0, 3: 4.0}

    t1 = normalize_scores(vis, move)
    t2 = normalize_scores(dict(vis), dict(move))
    assert t1 == t2

    thr1 = select_frames(t1, fps=4.0, min_interval_frames=0, target_fps=1.0, total_frames=4)
    thr2 = select_frames(t2, fps=4.0, min_interval_frames=0, target_fps=1.0, total_frames=4)
    assert thr1 == thr2
    assert selected_indices(t1, thr1, 0) == selected_indices(t2, thr2, 0)


# ---- process_video (guard, без YOLO) ----


def test_process_video_missing_file_raises():
    """Нет файла → VideoProcessingError (а не sys.exit). Модель не нужна — проверка идёт первой."""
    with pytest.raises(VideoProcessingError):
        process_video("definitely_no_such_video.mp4", model=None, cfg=Config())

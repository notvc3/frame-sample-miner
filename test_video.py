"""Тесты video: парсинг групп, поиск файлов, множители, глобальный ранг,
move-метрика (форма позы + перемещение, детекция движения камеры) + проброс флагов
CLI в cfg (main с подменённым запуском).

Все тесты без torch/видео — проверяют чистую логику (полный скоринг видео требует
модели и покрывается smoke-прогоном).
"""

import numpy as np
import pytest

from framesel import Config
from scoring import (
    _box_center,
    _box_diag,
    estimate_camera_homography,
    score_frame_move,
)
from video import (
    PRIORITY_WIDTH,
    clean_name,
    compute_group_multipliers,
    global_rank,
    parse_groups_file,
    resolve_video_paths,
)


# --------------------------------------------------------------------------- #
# Лёгкие fake-results (имитируют ultralytics Results без YOLO)
# --------------------------------------------------------------------------- #
class _FakeTensor:
    def __init__(self, arr):
        self._a = np.asarray(arr, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._a


class _FakeKpts:
    def __init__(self, xy, conf):
        self.xy = _FakeTensor(xy)
        self.conf = _FakeTensor(conf)


class _FakeBoxes:
    def __init__(self, xyxy):
        self.xyxy = _FakeTensor(xyxy)


class _FakeResult:
    """Один человек: poses (N,2), conf (N,), bbox (4,)."""

    def __init__(self, pose, conf, box):
        self.keypoints = _FakeKpts([pose], [conf])
        self.boxes = _FakeBoxes([box])


def _gray_textured(seed=0):
    """Текстурированный серый кадр, чтобы goodFeaturesToTrack нашёл углы."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(240, 320), dtype=np.uint8)


# --------------------------------------------------------------------------- #
# parse_groups_file
# --------------------------------------------------------------------------- #
def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_parse_groups_basic(tmp_path):
    p = _write(
        tmp_path / "g.yaml",
        "groups:\n  1:\n    - a\n    - b\n  2:\n    - c\n",
    )
    groups = parse_groups_file(p)
    assert groups == {"1": ["a", "b"], "2": ["c"]}


def test_parse_groups_empty_group_ignored(tmp_path):
    p = _write(tmp_path / "g.yaml", "groups:\n  1:\n    - a\n  2:\n  3: []\n")
    groups = parse_groups_file(p)
    assert groups == {"1": ["a"]}  # пустые группы 2 и 3 выпали


def test_parse_groups_duplicate_video_raises(tmp_path):
    p = _write(tmp_path / "g.yaml", "groups:\n  1:\n    - a\n  2:\n    - a\n")
    with pytest.raises(ValueError, match="в двух группах"):
        parse_groups_file(p)


def test_parse_groups_no_groups_raises(tmp_path):
    p = _write(tmp_path / "g.yaml", "groups:\n  1:\n  2: []\n")
    with pytest.raises(ValueError, match="нет ни одной непустой"):
        parse_groups_file(p)


def test_parse_groups_cyrillic_and_specials(tmp_path):
    p = _write(
        tmp_path / "g.yaml",
        "groups:\n  1:\n    - Сварка-1\n    - СИЗ+болгарка-3\n    - СИЗ сварщик-2\n",
    )
    groups = parse_groups_file(p)
    assert groups["1"] == ["Сварка-1", "СИЗ+болгарка-3", "СИЗ сварщик-2"]


# --------------------------------------------------------------------------- #
# resolve_video_paths
# --------------------------------------------------------------------------- #
def test_resolve_paths_finds_files(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"")
    (tmp_path / "b.mp4").write_bytes(b"")
    paths = resolve_video_paths(["a", "b"], [str(tmp_path)], ["mp4"])
    assert paths["a"].endswith("a.mp4")
    assert paths["b"].endswith("b.mp4")


def test_resolve_paths_case_insensitive_ext(tmp_path):
    (tmp_path / "a.MP4").write_bytes(b"")
    paths = resolve_video_paths(["a"], [str(tmp_path)], ["mp4"])
    assert paths["a"].endswith("a.MP4")


def test_resolve_paths_missing_raises(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="не найдены файлы"):
        resolve_video_paths(["a", "nope"], [str(tmp_path)], ["mp4"])


def test_resolve_paths_ambiguous_raises(tmp_path):
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "a.mp4").write_bytes(b"")
    (d2 / "a.mp4").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="неоднозначные"):
        resolve_video_paths(["a"], [str(d1), str(d2)], ["mp4"])


def test_resolve_paths_searches_multiple_dirs(tmp_path):
    root = tmp_path / "root"
    vids = tmp_path / "vids"
    root.mkdir()
    vids.mkdir()
    (root / "a.mp4").write_bytes(b"")
    (vids / "b.mp4").write_bytes(b"")
    paths = resolve_video_paths(["a", "b"], [str(root), str(vids)], ["mp4"])
    assert paths["a"].endswith("a.mp4")
    assert paths["b"].endswith("b.mp4")


# --------------------------------------------------------------------------- #
# compute_group_multipliers
# --------------------------------------------------------------------------- #
def test_multipliers_strength_zero_all_one():
    groups = {"1": ["a"], "2": ["b", "c"]}
    durations = {"a": 10.0, "b": 100.0, "c": 100.0}
    scale = compute_group_multipliers(groups, durations, strength=0.0, cap=3.0)
    assert scale == {"a": 1.0, "b": 1.0, "c": 1.0}


def test_multipliers_short_group_higher_than_long():
    # группа 1 короткая (10с), группа 2 длинная (200с) → у короткой множитель выше
    groups = {"1": ["a"], "2": ["b"]}
    durations = {"a": 10.0, "b": 200.0}
    scale = compute_group_multipliers(groups, durations, strength=0.5, cap=10.0)
    assert scale["a"] > 1.0 > scale["b"]
    # проверим саму формулу: L_сред = 105, множитель_a = (105/10)^0.5
    assert scale["a"] == pytest.approx((105.0 / 10.0) ** 0.5)
    assert scale["b"] == pytest.approx((105.0 / 200.0) ** 0.5)


def test_multipliers_cap_clamps():
    # три группы: две очень короткие, одна очень длинная → L_сред ≈ 334
    # множитель_long = 334/1000 ≈ 0.334 < пол 0.5; множитель_short = 334/1 ≫ потолок 2.0
    groups = {"1": ["a"], "2": ["b"], "3": ["c"]}
    durations = {"a": 1.0, "b": 1.0, "c": 1000.0}
    scale = compute_group_multipliers(groups, durations, strength=1.0, cap=2.0)
    assert scale["a"] == pytest.approx(2.0)  # упёрся в потолок
    assert scale["c"] == pytest.approx(0.5)  # упёрся в пол 1/cap


def test_multipliers_same_value_within_group():
    groups = {"1": ["a", "b"]}
    durations = {"a": 5.0, "b": 50.0}
    scale = compute_group_multipliers(groups, durations, strength=0.7, cap=5.0)
    assert scale["a"] == scale["b"]  # одна группа → один множитель


# --------------------------------------------------------------------------- #
# global_rank
# --------------------------------------------------------------------------- #
def test_global_rank_orders_by_score_descending():
    # vis_weight=1, move_weight=0 → total определяется только vis
    results = [
        {"name": "vidA", "selected": [(0, 10.0, 0.0), (5, 30.0, 0.0)]},
        {"name": "vidB", "selected": [(2, 20.0, 0.0)]},
    ]
    ranked = global_rank(results, vis_weight=1.0, move_weight=0.0)
    # самый высокий vis (30) → priority 0, дальше 20, затем 10
    order = [(p["name"], p["idx"], p["priority"]) for p in ranked]
    assert order == [("vidA", 5, 0), ("vidB", 2, 1), ("vidA", 0, 2)]


def test_global_rank_priorities_contiguous():
    results = [{"name": "v", "selected": [(0, 1.0, 0.0), (1, 2.0, 0.0), (2, 3.0, 0.0)]}]
    ranked = global_rank(results, 0.5, 0.5)
    assert sorted(p["priority"] for p in ranked) == [0, 1, 2]


def test_global_rank_tiebreak_deterministic():
    # равные score → стабильный порядок по (name, idx), не зависит от порядка видео
    results_a = [
        {"name": "b", "selected": [(0, 5.0, 5.0)]},
        {"name": "a", "selected": [(3, 5.0, 5.0)]},
    ]
    results_b = list(reversed(results_a))
    order_a = [(p["name"], p["idx"]) for p in global_rank(results_a, 0.5, 0.5)]
    order_b = [(p["name"], p["idx"]) for p in global_rank(results_b, 0.5, 0.5)]
    assert order_a == order_b == [("a", 3), ("b", 0)]


def test_global_rank_empty():
    assert global_rank([], 0.5, 0.5) == []


def test_global_rank_uses_global_normalization():
    # vis у vidB мал по своей шкале, но в общем пуле он средний — глобальная
    # нормировка должна это учитывать (а не растягивать каждое видео отдельно)
    results = [
        {"name": "vidA", "selected": [(0, 0.0, 0.0), (1, 100.0, 0.0)]},
        {"name": "vidB", "selected": [(0, 50.0, 0.0)]},
    ]
    ranked = global_rank(results, vis_weight=1.0, move_weight=0.0)
    priorities = {(p["name"], p["idx"]): p["priority"] for p in ranked}
    # vidB(50) глобально между vidA(0) и vidA(100)
    assert priorities[("vidA", 1)] == 0
    assert priorities[("vidB", 0)] == 1
    assert priorities[("vidA", 0)] == 2


# --------------------------------------------------------------------------- #
# clean_name + формат имени
# --------------------------------------------------------------------------- #
def test_clean_name_removes_underscores_and_spaces():
    assert clean_name("vid_1") == "vid1"
    assert clean_name("a_b_c") == "abc"
    assert clean_name("СИЗ сварщик-2") == "СИЗсварщик-2"  # пробел убираем
    assert clean_name("Сварка-1") == "Сварка-1"  # дефис не трогаем


def test_priority_zero_padding_sorts_correctly():
    # имена с zero-pad priority должны сортироваться по возрастанию приоритета
    names = [f"{pr:0{PRIORITY_WIDTH}d}_vid_frame000001.jpg" for pr in (0, 2, 10, 100)]
    assert names == sorted(names)


# --------------------------------------------------------------------------- #
# move-метрика: геометрия, детекция движения камеры, форма+перемещение
# --------------------------------------------------------------------------- #
def test_box_center_and_diag():
    box = np.array([0.0, 0.0, 100.0, 200.0])
    assert _box_center(box).tolist() == [50.0, 100.0]
    assert _box_diag(box) == pytest.approx((100**2 + 200**2) ** 0.5)


def test_camera_static_returns_none():
    # одинаковые кадры → нулевой оптический поток → камера статична → None
    gray = _gray_textured(seed=1)
    assert estimate_camera_homography(gray, gray.copy(), [], Config()) is None


def test_camera_moving_returns_homography():
    # сдвиг кадра на 12 px по x → поток выше порога → гомография не None
    gray = _gray_textured(seed=2)
    shifted = np.roll(gray, 12, axis=1)
    H = estimate_camera_homography(gray, shifted, [], Config())
    assert H is not None
    assert H.shape == (3, 3)


def test_score_frame_move_empty_results():
    vis, move, boxes, poses, cents = score_frame_move(
        [], None, [], [], [], _gray_textured(), Config()
    )
    assert vis == 0.0 and move == 0.0 and boxes == []


def test_score_frame_move_translation_detected():
    # человек с НЕизменной позой смещается вправо на 50px при статичной камере →
    # move отражает перемещение (translate > 0), форма ≈ 0
    pose = [[10.0, 10.0], [20.0, 40.0], [30.0, 60.0]]
    conf = [0.9, 0.9, 0.9]
    gray = _gray_textured(seed=3)
    cfg = Config()
    # кадр 1: bbox [0,0,100,200]
    r1 = [_FakeResult(pose, conf, [0.0, 0.0, 100.0, 200.0])]
    _, _, pb, pp, pc = score_frame_move([], None, [], [], [], gray, cfg)  # init prev пуст
    v1, m1, pb, pp, pc = score_frame_move(r1, None, [], [], [], gray, cfg)
    assert m1 == 0.0  # первый кадр — пары нет
    # кадр 2: тот же человек (та же поза), bbox сдвинут на +50 по x, камера статична
    pose2 = [[60.0, 10.0], [70.0, 40.0], [80.0, 60.0]]  # +50 по x (форма та же)
    r2 = [_FakeResult(pose2, conf, [50.0, 0.0, 150.0, 200.0])]
    v2, m2, *_ = score_frame_move(r2, gray, pb, pp, pc, gray.copy(), cfg)
    assert m2 > 0.0  # перемещение поймано


def test_score_frame_move_shape_detected():
    # человек на месте (тот же bbox), но поза изменилась → move отражает форму
    gray = _gray_textured(seed=4)
    cfg = Config()
    box = [0.0, 0.0, 100.0, 200.0]
    conf = [0.9, 0.9, 0.9]
    r1 = [_FakeResult([[10.0, 10.0], [20.0, 40.0], [30.0, 60.0]], conf, box)]
    _, _, pb, pp, pc = score_frame_move(r1, None, [], [], [], gray, cfg)
    # та же позиция/bbox, но точки разъехались (другая поза)
    r2 = [_FakeResult([[10.0, 10.0], [80.0, 120.0], [30.0, 60.0]], conf, box)]
    _, m2, *_ = score_frame_move(r2, gray, pb, pp, pc, gray.copy(), cfg)
    assert m2 > 0.0  # изменение формы поймано


def test_main_applies_settings_flags(monkeypatch, tmp_path):
    """Флаги настроек (--target-fps, --min-interval, ...) доходят до cfg воркеров."""
    import video

    vid = tmp_path / "a.mp4"
    vid.write_bytes(b"")
    weights = tmp_path / "x.pt"  # явный путь весов должен существовать
    weights.write_bytes(b"")
    seen = {}

    def fake_per_video(paths, cfg, workers):
        seen["cfg"] = cfg

    monkeypatch.setattr(video, "run_per_video", fake_per_video)
    argv = ["video.py", "--videos", str(vid), "--per-video", "--workers", "1"]
    argv += ["--model", str(weights)]
    monkeypatch.setattr("sys.argv", argv + ["--target-fps", "3.0", "--min-interval", "0.2"])
    video.main()
    cfg = seen["cfg"]
    assert (cfg.target_fps, cfg.min_interval_sec, cfg.model_path) == (3.0, 0.2, str(weights))

    # невалидные настройки → parser.error (SystemExit) до запуска воркеров
    for bad in (["--vis-weight", "0", "--move-weight", "0"], ["--process-every", "0"]):
        monkeypatch.setattr("sys.argv", argv + bad)
        with pytest.raises(SystemExit):
            video.main()


def test_main_exit_code_on_nothing_saved(monkeypatch, tmp_path, caplog):
    """0 сохранённых кадров / 0 успешных видео → код выхода 1;
    diversity без --per-video — предупреждение."""
    import video

    vid = tmp_path / "a.mp4"
    vid.write_bytes(b"")
    weights = tmp_path / "x.pt"
    weights.write_bytes(b"")
    argv = ["video.py", "--videos", str(vid), "--workers", "1", "--model", str(weights)]
    manifest = {"frames_saved": 0, "videos_processed": 1, "videos_failed": []}
    monkeypatch.setattr(video, "video_duration_sec", lambda p: 10.0)
    monkeypatch.setattr(video, "run_export", lambda *a, **k: manifest)
    monkeypatch.setattr("sys.argv", argv + ["--select", "diversity"])
    with caplog.at_level("WARNING", logger=video.logger.name):
        with pytest.raises(SystemExit) as exc:
            video.main()
    assert exc.value.code == 1
    assert "без --per-video не поддерживается" in caplog.text

    monkeypatch.setattr(video, "run_per_video", lambda paths, cfg, workers: 0)
    monkeypatch.setattr("sys.argv", argv + ["--per-video"])
    with pytest.raises(SystemExit) as exc:
        video.main()
    assert exc.value.code == 1


def test_ensure_weights_raises_on_unknown_stock_name(monkeypatch, tmp_path):
    """Опечатка в стоковом имени: ultralytics ничего не качает и молча возвращает имя."""
    import ultralytics.utils.downloads as dl

    import video

    missing = str(tmp_path / "yolo26q-poze.pt")
    monkeypatch.setattr(dl, "attempt_download_asset", lambda f: missing)
    with pytest.raises(FileNotFoundError):
        video._ensure_weights(Config(model_path=missing))

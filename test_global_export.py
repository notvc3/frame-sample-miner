"""Тесты global_export: парсинг групп, поиск файлов, множители, глобальный ранг.

Все тесты без torch/видео — проверяют чистую логику (скоринг видео требует модели и
покрывается отдельно при реальном прогоне).
"""

import pytest

from global_export import (
    PRIORITY_WIDTH,
    clean_name,
    compute_group_multipliers,
    global_rank,
    parse_groups_file,
    resolve_video_paths,
)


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

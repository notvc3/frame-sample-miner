"""
Автотесты для framesel.py.

Запуск:
  pytest test_framesel.py        # все тесты
  pytest test_framesel.py -v     # подробный вывод
"""

from framesel import normalize_scores, select_frames


# ---- normalize_scores ----

def test_normalize_scores_basic():
    """Два кадра с разными значениями — оба должны попасть в [0, 100]."""
    vis = {0: 10.0, 1: 20.0}
    move = {0: 5.0, 1: 15.0}
    result = normalize_scores(vis, move)

    assert len(result) == 2
    assert 0 in result and 1 in result
    # vis=10 → 0, vis=20 → 100; move=5 → 0, move=15 → 100
    # total: кадр 0 = 0, кадр 1 = 200
    assert result[0] == 0.0
    assert result[1] == 200.0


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


# ---- select_frames ----

def test_select_frames_basic():
    """Три кадра, fps=3 → target=1 кадр → порог между 100 и 200."""
    scores = {0: 0.0, 1: 100.0, 2: 200.0}
    threshold = select_frames(scores, frame_count=3, fps=3.0, min_interval_frames=0, target_fps=1.0)

    assert 100.0 < threshold <= 201.0


def test_select_frames_min_interval():
    """Интервал 2 кадра — кадры 0 и 1 слишком близко, только 0 и 2 могут быть вместе."""
    scores = {0: 200.0, 1: 100.0, 2: 200.0}
    threshold = select_frames(scores, frame_count=3, fps=1.0, min_interval_frames=2, target_fps=1.0)

    assert threshold > 0.0


def test_select_frames_single_frame():
    """Всего один кадр с единственным score — порог равен этому score."""
    scores = {0: 50.0}
    threshold = select_frames(scores, frame_count=1, fps=1.0, min_interval_frames=0, target_fps=1.0)

    assert threshold == 50.0

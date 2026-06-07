"""Тесты для batch.py — консервативная формула числа воркеров.

plan_workers — чистая функция (железо передаётся аргументами), поэтому torch/GPU
не нужны: проверяем и CPU-, и GPU-ветку детерминированно.
"""

from batch import plan_workers, read_workers_cache, write_workers_cache


def test_one_video_is_sequential():
    """Одно видео — параллелить нечего, всегда 1 воркер."""
    assert plan_workers(1, cores=16, has_cuda=False) == 1
    assert plan_workers(1, cores=64, has_cuda=True, free_vram_gb=24.0) == 1


def test_cpu_capped_by_cores():
    """На CPU потолок — ядра: workers * threads_per_worker <= cores."""
    # 16 ядер / 4 потока = 4 воркера, видео достаточно
    assert plan_workers(8, cores=16, has_cuda=False, threads_per_worker=4) == 4
    # видео меньше, чем позволяют ядра — упираемся в число видео
    assert plan_workers(2, cores=16, has_cuda=False, threads_per_worker=4) == 2
    # мало ядер — не опускаемся ниже 1
    assert plan_workers(8, cores=4, has_cuda=False, threads_per_worker=4) == 1


def test_gpu_big_capped_by_cores():
    """Большая GPU (24 ГБ): VRAM не лимит, упираемся в ядра."""
    workers = plan_workers(
        8,
        cores=16,
        has_cuda=True,
        free_vram_gb=24.0,
        threads_per_worker=4,
        per_worker_vram_gb=1.5,
    )
    assert workers == 4  # vram_cap=int(24*0.8/1.5)=12, cpu_cap=4 → min


def test_gpu_small_capped_by_vram():
    """Маленькая GPU: VRAM становится узким местом, а не ядра."""
    workers = plan_workers(
        8,
        cores=32,
        has_cuda=True,
        free_vram_gb=4.0,
        threads_per_worker=4,
        per_worker_vram_gb=1.5,
    )
    assert workers == 2  # vram_cap=int(4*0.8/1.5)=2, cpu_cap=8 → min


def test_gpu_tiny_vram_floor_one():
    """Совсем мало VRAM — не опускаемся ниже 1 воркера."""
    workers = plan_workers(
        8,
        cores=32,
        has_cuda=True,
        free_vram_gb=1.0,
        threads_per_worker=4,
        per_worker_vram_gb=1.5,
    )
    assert workers == 1  # vram_cap=int(1*0.8/1.5)=0 → max(1, 0)


def test_workers_cache_roundtrip(tmp_path):
    """write → read возвращает то же число (bench пишет, batch читает)."""
    p = str(tmp_path / ".bench_workers")
    write_workers_cache(6, p)
    assert read_workers_cache(p) == 6


def test_read_workers_cache_missing(tmp_path):
    """Нет файла → None (batch упадёт на auto-формулу)."""
    assert read_workers_cache(str(tmp_path / "nope")) is None


def test_read_workers_cache_corrupt(tmp_path):
    """Битое содержимое → None, не падаем."""
    p = tmp_path / ".bench_workers"
    p.write_text("мусор")
    assert read_workers_cache(str(p)) is None

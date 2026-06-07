"""Пакетная обработка видео по маске (по умолчанию vids/*.mp4).

Настройки — те же CLI-флаги, что у framesel.py (общий парсер), плюс --videos
(маска файлов) и --workers (число параллельных процессов).

Параллелизм по видео (--workers > 1): каждый процесс грузит СВОЮ модель и
обрабатывает одно видео. Так нужно, потому что model.track(persist=True) хранит
состояние трекера и не делится между видео. Число воркеров для 'auto' угадывается
консервативно по железу (без калибровки) — см. plan_workers; точное значение
всегда можно задать флагом --workers N. Ошибка на одном видео не роняет батч.
"""

import argparse
import concurrent.futures as cf
import glob
import logging
import multiprocessing as mp
import os
import time

from framesel import (
    Config,
    add_settings_args,
    apply_settings_args,
    load_config,
    process_video,
    set_seed,
)

logger = logging.getLogger("batch")

# Консервативные оценки для 'auto' (угаданы, не измерены). Принцип: лучше
# недооценить число воркеров, чем словить OOM/перегрузку. Под конкретное железо
# и модель тонкая настройка — флагом --workers N.
THREADS_PER_WORKER = 4  # потоков torch/cv2 на воркер (делим ядра, не переподписываем)
# Оценка VRAM на процесс под GPU-дефолт yolo26m (веса + CUDA-контекст + буферы).
PER_WORKER_VRAM_GB = 2.5
VRAM_HEADROOM = 0.8  # занимаем не более 80% свободной VRAM

# Локальный кэш оптимального числа воркеров: bench.py пишет, batch (--workers auto)
# читает. Машинно-специфичен → вне git (см. .gitignore), а не в общем config.yaml.
WORKERS_CACHE = ".bench_workers"


def plan_workers(
    n_videos: int,
    cores: int,
    has_cuda: bool,
    free_vram_gb: float = 0.0,
    threads_per_worker: int = THREADS_PER_WORKER,
    per_worker_vram_gb: float = PER_WORKER_VRAM_GB,
    vram_headroom: float = VRAM_HEADROOM,
) -> int:
    """Консервативно оценивает число параллельных воркеров по железу (без калибровки).

    Это эвристика, а не замер. На CPU узкое место — ядра: workers*threads_per_worker
    не должно превышать cores. На GPU добавляется потолок по VRAM (на процесс грузится
    своя модель + CUDA-контекст). Возвращает минимум из всех потолков, но >= 1.
    """
    if n_videos <= 1:
        return 1
    cpu_cap = max(1, cores // threads_per_worker)
    if has_cuda:
        vram_cap = max(1, int((free_vram_gb * vram_headroom) // per_worker_vram_gb))
        return min(n_videos, cpu_cap, vram_cap)
    return min(n_videos, cpu_cap)


def auto_workers(n_videos: int) -> int:
    """Собирает факты о железе (ядра, CUDA, свободная VRAM) и зовёт plan_workers.

    Без torch или без CUDA считается как чистый CPU-случай.
    """
    cores = os.cpu_count() or 1
    has_cuda = False
    free_vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            has_cuda = True
            free_vram_gb = torch.cuda.mem_get_info()[0] / 1e9
    except Exception:  # noqa: BLE001 — torch необязателен для расчёта
        pass
    return plan_workers(n_videos, cores, has_cuda, free_vram_gb)


def read_workers_cache(path: str = WORKERS_CACHE) -> int | None:
    """Читает закэшированное число воркеров (его пишет bench.py). None, если нет/битый."""
    try:
        with open(path) as f:
            return max(1, int(f.read().strip()))
    except (OSError, ValueError):
        return None


def write_workers_cache(workers: int, path: str = WORKERS_CACHE) -> None:
    """Сохраняет оптимальное число воркеров (вызывает bench.py) в локальный кэш вне git."""
    with open(path, "w") as f:
        f.write(str(workers))


def _process_one(video: str, cfg: Config, threads: int) -> tuple[str, bool, str, float]:
    """Обрабатывает одно видео в отдельном процессе: своя модель, свой seed, свои потоки.

    Возвращает (видео, успех, текст_ошибки, секунды). Исключение не пробрасывается
    наружу — одно битое видео не должно ронять весь пул.
    """
    import time as _time

    import cv2
    import torch
    from ultralytics import YOLO

    from framesel import process_video, set_seed

    # Не переподписываем ядра: суммарно workers * threads ~ число ядер.
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    set_seed(cfg.seed)  # воспроизводимость в каждом процессе

    t0 = _time.perf_counter()
    try:
        model = YOLO(cfg.model_path)
        process_video(video, model, cfg)
        return (video, True, "", _time.perf_counter() - t0)
    except Exception as exc:  # noqa: BLE001 — одно битое видео не роняет батч
        return (video, False, str(exc), _time.perf_counter() - t0)


def _run_sequential(videos: list[str], cfg: Config) -> None:
    """Последовательная обработка: модель грузится один раз и переиспользуется."""
    from ultralytics import YOLO

    model = YOLO(cfg.model_path)
    ok = 0
    for i, video in enumerate(videos, 1):
        logger.info("[%d/%d] %s", i, len(videos), video)
        t0 = time.perf_counter()
        try:
            process_video(video, model, cfg)
            ok += 1
            logger.info("  OK (%.1fs)", time.perf_counter() - t0)
        except Exception as exc:  # noqa: BLE001 — одно битое видео не роняет батч
            logger.error("  ОШИБКА: %s", exc)
    logger.info("Готово: %d/%d успешно.", ok, len(videos))


def _run_parallel(videos: list[str], cfg: Config, workers: int) -> None:
    """Параллельная обработка: воркер на процесс, своя модель в каждом."""
    threads = max(1, (os.cpu_count() or 1) // workers)
    logger.info("Параллельно: %d воркеров × %d потоков", workers, threads)

    # Большие видео первыми (LPT): короче «хвост», когда остальные уже готовы.
    ordered = sorted(videos, key=os.path.getsize, reverse=True)
    # spawn (а не fork) — обязателен для безопасной работы с CUDA в дочерних процессах.
    ctx = mp.get_context("spawn")

    ok = 0
    done = 0
    total = len(videos)
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futures = {ex.submit(_process_one, v, cfg, threads): v for v in ordered}
        for fut in cf.as_completed(futures):
            video, success, err, dt = fut.result()
            done += 1
            if success:
                ok += 1
                logger.info("[%d/%d] OK %s (%.1fs)", done, total, video, dt)
            else:
                logger.error("[%d/%d] ОШИБКА %s: %s", done, total, video, err)
    logger.info("Готово: %d/%d успешно.", ok, total)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    parser = argparse.ArgumentParser(description="Пакетная обработка видео по маске")
    parser.add_argument(
        "--videos",
        default="vids/*.mp4",
        help="glob-маска видеофайлов (default: vids/*.mp4)",
    )
    parser.add_argument(
        "--workers",
        default="auto",
        help="число параллельных процессов или 'auto' (default: auto)",
    )
    add_settings_args(parser, cfg)
    args = parser.parse_args()

    try:
        apply_settings_args(cfg, args)
    except ValueError as exc:
        parser.error(str(exc))  # чистый вывод usage + сообщение, exit(2)
    set_seed(cfg.seed)

    videos = sorted(glob.glob(args.videos))
    logger.info("Найдено видео: %d", len(videos))
    if not videos:
        return

    if args.workers == "auto":
        cached = read_workers_cache()
        if cached is not None:
            workers = cached
            logger.info("Число воркеров из кэша %s: %d (от bench.py)", WORKERS_CACHE, workers)
        else:
            workers = auto_workers(len(videos))
    else:
        try:
            workers = max(1, int(args.workers))
        except ValueError:
            parser.error(f"--workers: ожидается число или 'auto', получено {args.workers!r}")
    workers = min(workers, len(videos))

    if workers == 1:
        _run_sequential(videos, cfg)
    else:
        _run_parallel(videos, cfg, workers)


if __name__ == "__main__":
    main()

"""bench.py — подбор оптимального --workers под текущее железо.

Бенчит на первых --n самых маленьких видео (по умолчанию из vids/) при разном числе
воркеров через video.run_per_video (process_video с save_outputs=False — без записи),
печатает speedup. Оптимум зависит от inference_size: на тяжёлом разрешении один
процесс насыщает GPU и параллелизм вредит, на лёгком — узкое место CPU-декод и
воркеры помогают (≈ число ядер).

Пример:
    python bench.py --n 4 --workers-list 1,2,4 --max-frames 150
"""

import argparse
import glob
import logging
import os
import time

import video
from framesel import Config, add_settings_args, apply_settings_args, load_config, set_seed

logger = logging.getLogger("bench")

DEFAULT_BENCH_FRAMES = 150  # кадров на видео по умолчанию (короткий замер)


def _timed_run(paths: dict[str, str], cfg: Config, workers: int) -> float:
    """Wall-время per-video обработки при заданном числе воркеров (без записи артефактов)."""
    t0 = time.perf_counter()
    if video.run_per_video(paths, cfg, workers) == 0:
        raise SystemExit(f"все видео упали при workers={workers}")
    return time.perf_counter() - t0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    parser = argparse.ArgumentParser(description="Бенчмарк числа воркеров видео-входа")
    parser.add_argument("--videos", default="vids/*.mp4", help="маска видео (default: vids/*.mp4)")
    parser.add_argument(
        "--n", type=int, default=4, help="сколько видео взять, самые маленькие (default: 4)"
    )
    parser.add_argument(
        "--workers-list",
        default="1,2,4",
        help="варианты числа воркеров через запятую (default: 1,2,4)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help=f"кадров на видео для замера (0 → {DEFAULT_BENCH_FRAMES})",
    )
    add_settings_args(parser, cfg)
    args = parser.parse_args()

    try:
        apply_settings_args(cfg, args)
    except ValueError as exc:
        parser.error(str(exc))

    # Бенч меряет вычисление: ограничиваем кадры и не пишем артефакты.
    cfg.max_frames = args.max_frames if args.max_frames > 0 else DEFAULT_BENCH_FRAMES
    cfg.save_outputs = False
    set_seed(cfg.seed)

    files = sorted(glob.glob(args.videos), key=os.path.getsize)[: max(1, args.n)]
    if len(files) < 2:
        parser.error(f"нужно >= 2 видео, найдено {len(files)} по маске {args.videos!r}")
    paths = {os.path.splitext(os.path.basename(f))[0]: f for f in files}

    try:
        workers_list = sorted({max(1, int(x)) for x in args.workers_list.split(",")})
    except ValueError:
        parser.error(
            f"--workers-list: ожидаются числа через запятую, получено {args.workers_list!r}"
        )

    # Внутренний прогресс приглушаем — печатаем только итоговую таблицу.
    logging.getLogger("video").setLevel(logging.WARNING)
    logger.info(
        "Бенч: %d видео × %d кадров, варианты воркеров: %s",
        len(paths),
        cfg.max_frames,
        workers_list,
    )

    video._ensure_weights(cfg)  # докачка/импорт ultralytics — вне первого замера
    base = None
    best = (0, 0.0)  # (workers, speedup)
    for w in workers_list:
        w = min(w, len(paths))
        dt = _timed_run(paths, cfg, w)
        if base is None:
            base = dt
        speedup = base / dt if dt else 0.0
        logger.info("  workers=%-2d : %6.1f с  (%.2fx)", w, dt, speedup)
        if speedup > best[1]:
            best = (w, speedup)

    logger.info(
        "\nЛучший вариант: --workers %d  (%.2fx к workers=%d)", best[0], best[1], workers_list[0]
    )


if __name__ == "__main__":
    main()

"""profile_stages.py — профиль стадий обработки кадра: где узкое место, стоит ли батчинг.

(Имя НЕ profile.py — иначе затенял бы stdlib-модуль profile при запуске из cwd.)

Прогоняет process_video на первых --max-frames кадрах нескольких видео
ПОСЛЕДОВАТЕЛЬНО (один процесс — чтобы тайминги стадий были чистыми, без
конкуренции воркеров) и печатает долю времени по стадиям:
  decode      — чтение кадра + resize
  infer       — model.track (YOLO + трекинг)  ← это ускоряет батчинг на GPU
  homography  — ORB + RANSAC (компенсация камеры)
  score       — расчёт vis/move score

Высокая доля infer → батчинг на GPU даст много; высокая доля decode/homography →
батчинг инференса поможет слабо (узкое место в CPU-части).

Артефакты не пишутся (save_outputs=False), кадры ограничены (--max-frames).

Пример:
    python profile_stages.py --n 2 --max-frames 200
"""

import argparse
import glob
import logging
import os
import time

from framesel import add_settings_args, apply_settings_args, load_config, process_video, set_seed

logger = logging.getLogger("profile")

DEFAULT_PROFILE_FRAMES = 200
STAGES = ("decode", "infer", "homography", "score")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    parser = argparse.ArgumentParser(description="Профиль стадий обработки кадра")
    parser.add_argument("--videos", default="vids/*.mp4", help="маска видео (default: vids/*.mp4)")
    parser.add_argument("--n", type=int, default=2, help="сколько видео взять (default: 2)")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help=f"кадров на видео (0 → {DEFAULT_PROFILE_FRAMES})",
    )
    add_settings_args(parser, cfg)
    args = parser.parse_args()

    try:
        apply_settings_args(cfg, args)
    except ValueError as exc:
        parser.error(str(exc))

    cfg.max_frames = args.max_frames if args.max_frames > 0 else DEFAULT_PROFILE_FRAMES
    cfg.save_outputs = False
    set_seed(cfg.seed)

    videos = sorted(glob.glob(args.videos), key=os.path.getsize)[: max(1, args.n)]
    if not videos:
        parser.error(f"видео не найдены по маске {args.videos!r}")

    from ultralytics import YOLO

    model = YOLO(cfg.model_path)

    logging.getLogger("framesel").setLevel(logging.WARNING)  # приглушить покадровый лог
    logger.info("Профиль: %d видео × %d кадров", len(videos), cfg.max_frames)

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    for video in videos:
        try:
            process_video(video, model, cfg, timings=timings)
        except Exception as exc:  # noqa: BLE001 — одно битое видео не роняет профиль
            logger.error("ОШИБКА %s: %s", video, exc)
    wall = time.perf_counter() - t0

    measured = sum(timings.values())
    if measured == 0:
        logger.error("Нет данных — ни одного кадра не обработано (YOLO не нашёл людей?)")
        return

    logger.info("\n%-12s %10s %8s", "стадия", "сек", "%")
    for stage in STAGES:
        s = timings.get(stage, 0.0)
        logger.info("%-12s %10.2f %7.1f%%", stage, s, 100 * s / measured)
    logger.info("%-12s %10.2f", "сумма стадий", measured)
    logger.info("%-12s %10.2f", "wall total", wall)

    infer_pct = 100 * timings.get("infer", 0.0) / measured
    verdict = (
        "Инференс доминирует → батчинг на GPU даст заметный выигрыш."
        if infer_pct >= 50
        else "Инференс — не главное узкое место; батчинг ускорит только его долю "
        "(смотри decode/homography)."
    )
    logger.info("\nИнференс: %.0f%% времени стадий. %s", infer_pct, verdict)


if __name__ == "__main__":
    main()

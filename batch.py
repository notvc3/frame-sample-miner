"""Пакетная обработка видео по маске (по умолчанию vids/*.mp4).

Модель грузится один раз и переиспользуется в памяти для всех видео; ошибка
на одном видео не останавливает батч. Настройки задаются теми же CLI-флагами,
что и у framesel.py (общий парсер), плюс --videos для маски файлов.
"""

import argparse
import glob
import logging
import time

from framesel import (
    add_settings_args,
    apply_settings_args,
    load_config,
    process_video,
    set_seed,
)

logger = logging.getLogger("batch")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    parser = argparse.ArgumentParser(description="Пакетная обработка видео по маске")
    parser.add_argument(
        "--videos",
        default="vids/*.mp4",
        help="glob-маска видеофайлов (default: vids/*.mp4)",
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

    # Загружаем модель один раз — переиспользуем для всех видео.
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
        except Exception as exc:  # noqa: BLE001 — одно битое видео не должно ронять батч
            logger.error("  ОШИБКА: %s", exc)

    logger.info("Готово: %d/%d успешно.", ok, len(videos))


if __name__ == "__main__":
    main()

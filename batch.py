"""Пакетная обработка всех видео из vids/.

В отличие от прежней версии (subprocess на каждое видео, перезагрузка YOLO
каждый раз), модель грузится один раз и переиспользуется в памяти для всех
видео — это заметно быстрее. Ошибка на одном видео не останавливает батч.
"""

import glob
import logging
import time

from framesel import load_config, process_video, set_seed

logger = logging.getLogger("batch")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    set_seed(cfg.seed)

    videos = sorted(glob.glob("vids/*.mp4"))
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

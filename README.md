# Frame Sample Miner

Отбор ключевых кадров из видео с компенсацией движения камеры.

## Как работает

1. **YOLOv8-pose** детектит людей и ключевые точки на каждом кадре
2. **ORB + гомография** компенсирует движение камеры между кадрами
3. Каждому кадру присваивается **score** по двум критериям:
   - **visibility** — штраф за перекрытие точек (низкий confidence)
   - **movement** — изменение позы человека (с вычетом движения камеры)
4. Отбираются кадры с наивысшим score, с соблюдением минимального интервала

## Установка

```bash
pip install -r requirements.txt
```

Модель `yolov8n-pose.pt` скачается автоматически при первом запуске.

## Конфигурация

Настройки в `config.yaml` (значения по умолчанию — в коде):

```yaml
target_fps: 1.0
min_interval_sec: 0.5
process_every_n: 1
inference_size: [1280, 720]
orb_features: 300
# ... см. config.yaml
```

CLI-флаги переопределяют значения из конфига.

## Использование

```bash
# Базовый запуск
python framesel.py vids/dig3.mp4

# С настройками
python framesel.py vids/dig3.mp4 --target-fps 2.0 --process-every 3

# Справка
python framesel.py --help
```

### Параметры

| Флаг | По умолчанию | Описание |
|---|---|---|
| `video` | — | Путь к видеофайлу (обязательный) |
| `--target-fps` | 1.0 | Целевая частота кадров (считается по части видео, где есть люди) |
| `--min-interval` | 0.5 | Минимальный интервал между кадрами, сек |
| `--process-every` | 1 | Обрабатывать каждый N-й кадр |
| `--orb-features` | 300 | Число ORB-фич для гомографии |

## Результат

Для `vids/dig3.mp4` создаётся директория `vids/dig3/`:

```
vids/dig3/
├── selected_frames/        # Отобранные кадры (jpg)
│   ├── frame_000000.jpg
│   └── ...
├── selected_frames.json    # Список индексов отобранных кадров
├── vis_scores.json         # Visibility-оценки по кадрам
├── move_scores.json        # Movement-оценки по кадрам
└── total_scores.json       # Итоговые оценки
```

## Пакетная обработка

```bash
python batch.py
```

## Тесты

```bash
pytest test_framesel.py -v
```

## Зависимости

- Python ≥ 3.10
- OpenCV, NumPy, PyTorch, Ultralytics YOLO
- pytest (для тестов)

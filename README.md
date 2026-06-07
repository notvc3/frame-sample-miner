# Frame Sample Miner

Отбор ключевых кадров из видео с компенсацией движения камеры.

## Как работает

1. **YOLO26-pose** детектит людей и ключевые точки на каждом кадре
2. **ORB + гомография** компенсирует движение камеры между кадрами (фичи берутся
   с фона: bbox людей маскируются, чтобы оценивать движение камеры, а не людей)
3. Каждому кадру присваивается **score** по двум критериям:
   - **visibility** — штраф за перекрытие точек (низкий confidence)
   - **movement** — изменение позы человека (с вычетом движения камеры)
4. Отбираются кадры с наивысшим score, с соблюдением минимального интервала

## Установка

```bash
python -m venv venv
source venv/bin/activate           # Windows: venv\Scripts\activate
pip install -r requirements.txt    # точные версии; полный lock — requirements.lock.txt
```

Веса модели (`yolo26n-pose.pt`) ultralytics скачает автоматически при первом
запуске, если файла нет. Имя, SHA-256 и источник зафиксированы в
[`models.lock.json`](models.lock.json) — это «lock-файл» для артефакта модели.

## Конфигурация

Настройки в [`config.yaml`](config.yaml) (значения по умолчанию — в коде):

```yaml
model_path: yolo26n-pose.pt
seed: 0
target_fps: 1.0
min_interval_sec: 0.5
process_every_n: 1
inference_size: [1280, 720]
# ... см. config.yaml
```

CLI-флаги переопределяют значения из конфига, конфиг — дефолты в коде.

## Использование

```bash
# Базовый запуск
python framesel.py vids/dig3.mp4

# С настройками
python framesel.py vids/dig3.mp4 --target-fps 2.0 --model yolo26n-pose.pt

# Сместить отбор в сторону движения (movement важнее перекрытия точек)
python framesel.py vids/dig3.mp4 --vis-weight 0.3 --move-weight 0.7

# Справка
python framesel.py --help
```

Итоговый score кадра — взвешенная сумма двух критериев, каждый нормирован в
`[0, 100]`: `total = vis_weight·vis + move_weight·move`. Доли делятся на свою
сумму, поэтому важно только соотношение (`0.7/0.3` == `7/3`); при равных весах
`0.5/0.5` критерии влияют поровну (поведение по умолчанию).

### Параметры

| Флаг | По умолчанию | Описание |
|---|---|---|
| `video` | — | Путь к видеофайлу (обязательный) |
| `--model` | yolo26n-pose.pt | Путь к весам YOLO-pose |
| `--target-fps` | 1.0 | Целевая частота кадров (по части видео, где есть люди) |
| `--min-interval` | 0.5 | Минимальный интервал между кадрами, сек |
| `--vis-weight` | 0.5 | Доля visibility-критерия в итоговом score |
| `--move-weight` | 0.5 | Доля movement-критерия в итоговом score |
| `--process-every` | 1 | Обрабатывать каждый N-й кадр (см. «Ограничения») |
| `--orb-features` | 300 | Число ORB-фич для гомографии |
| `--seed` | 0 | Seed для воспроизводимости |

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
├── total_scores.json       # Итоговые оценки
└── run_info.json           # Манифест запуска (см. ниже)
```

### Трекинг экспериментов (`run_info.json`)

Каждый запуск пишет манифест с параметрами, версиями и метриками — лёгкий трекинг
экспериментов без внешних сервисов. Так запуск можно воспроизвести и сравнить:

- `config` — все гиперпараметры скоринга и отбора;
- `model.path` / `model.sha256` — какие именно веса использовались;
- `library_versions` — версии opencv / numpy / ultralytics / torch;
- `metrics` — `frames_processed`, `frames_selected`, `threshold`, min/max/mean score;
- `video` — путь, размер, fps, число кадров; `started_at`, `elapsed_sec`.

## Пакетная обработка

```bash
# Все vids/*.mp4 с настройками по умолчанию
python batch.py

# Те же флаги, что у framesel.py, применяются ко всем видео; маска — через --videos
python batch.py --videos "data/*.mp4" --vis-weight 0.3 --move-weight 0.7
```

Обрабатывает видео по маске (`--videos`, по умолчанию `vids/*.mp4`). Модель
загружается **один раз** и переиспользуется для всех видео; ошибка на одном видео
не останавливает батч. Настройки задаются теми же CLI-флагами, что и у
`framesel.py` (общий парсер) — кроме позиционного файла: у батча вместо него
маска `--videos`.

## Воспроизводимость

- **Точные версии**: `requirements.txt` фиксирует прямые зависимости через `==`,
  `requirements.lock.txt` (`pip freeze`) — полный список с транзитивными.
  Lock-файл закреплён под **Python 3.14** (версия CI и разработки). Регенерация:
  ```bash
  python3.14 -m venv venv && source venv/bin/activate
  pip install -r requirements.txt && pip freeze > requirements.lock.txt
  ```
  (требует установки torch/ultralytics — несколько ГБ).
- **Seed**: `seed` в конфиге / `--seed` фиксирует random / numpy / torch.
- **Версионирование модели**: `models.lock.json` хранит SHA-256 и источник весов;
  фактический хеш пишется в `run_info.json` при каждом запуске.

## Разработка (CI / линтер)

```bash
ruff check .          # линтер
ruff format .         # форматтер
pytest -v             # тесты
pre-commit install    # хуки перед коммитом (ruff + защита от больших файлов)
```

[GitHub Actions](.github/workflows/ci.yml) на каждый push/PR гоняет `ruff` и
`pytest`. Тесты проверяют чистую логику и не требуют torch/ultralytics (тяжёлые
импорты ленивые), поэтому CI быстрый.

## Ограничения

- **`process_every_n` ограничен интервалом между кадрами.** `model.track(persist=True)`
  ассоциирует треки по соседним кадрам. Если интервал `process_every_n / fps` превышает
  `MAX_SAMPLE_INTERVAL_SEC = 0.2 с` (эмпирический ориентир под спокойное движение людей),
  ID начинают скакать и `move_score` теряет точность — в этом случае выводится
  предупреждение. На число отбираемых кадров это не влияет (цель считается от полной длины
  видео); порог при желании калибруется под свои данные.
- **Порог отбора подбирается дискретно** (1000 шагов по диапазону score): берётся
  наибольший порог, при котором кадров всё ещё `>= target_count`, поэтому
  фактическое число кадров — ближайшее к целевому сверху.

## Зависимости

- Python 3.14 (тестируемая и поддерживаемая версия; код совместим с 3.10+)
- OpenCV (headless), NumPy, PyTorch, Ultralytics YOLO
- pytest, ruff (для разработки)

# Project status

Дата: 2026-12-11. Версия: **0.0.1, foundation / лабораторная итерация**.
Полный v0.0 и веб-MVP ещё не завершены.

## Выполнено

- Проверены исходная папка, Git, Docker Desktop, Node, RAM, GPU и свободный диск.
- Python 3.12.12 установлен внутри workspace; зависимости ядра закреплены uv.lock.
- Три независимых локальных репозитория в `feature/bootstrap`; без remotes.
- Предварительное исследование пяти систем дубляжа и трёх альтернатив, снимок HEAD/SHA.
- ADR: собственное модульное ядро с заменяемыми локальными AI-провайдерами.
- CLI doctor/probe, MediaEngine metadata validation и семь provider contracts.
- В соседней лаборатории подготовлены реальный CPU MMS runner, 32 фразы и 5 диалогов.
- CPU test container, non-root, read-only, runtime network off, resource limits.

## Фактические проверки

- Windows Python 3.12.12: **18 pytest passed**.
- Linux Docker CPU container: **18 pytest passed**, exit code 0.
- Лабораторные проверки без загрузки модели: **8 pytest passed**.
- Ruff check / format: passed для ядра и лаборатории.
- Compose config: passed. Git ignore проверен для .env, весов и WAV.
- Реальный CPU MMS TTS: **32/32 WAV**, 91.104 с аудио, 31.286 с synthesis,
  RTF 0.343; sampled peak RSS 0.627 GiB. См. docs/BENCHMARKS.md.
- Проверены формат WAV, SHA256, длительности и соответствие корпусу.
- GitHub Actions подготовлены, но в GitHub не запускались.

## Окружение и ограничения

GTX1660Ti 6 ГБ VRAM; RAM 31.9 GiB; driver 610.88; Docker Desktop 4.37.1,
Engine 27.4.0, Compose 2.31.0; Node 22.15.0; uv 0.11.7.
FFmpeg/FFprobe на Windows отсутствуют. Реального probe видеоролика ещё не было.
CUDA inference, контейнерный GPU, перевод и сквозной дубляж не тестировались.
Нет web/API/DB/queue/storage, авторизации, budget enforcement, TTL и recovery.
Ни одна модель не допущена в публичный production. MMS — только private research.

## Запуск

`uv sync --frozen`; `uv run --frozen tatardub doctor`; `uv run --frozen pytest`.
Из соседнего infra: `docker compose -f compose.cpu-test.yml run --build --rm core-tests`.
Windows bootstrap и benchmark команды: docs/DEVELOPMENT.md.

## Следующий этап

Первый результат готов к просмотру: `../tatardub-lab/results/mms-first/review.html`.
Владелец прослушивает TTS и проверяет черновики татарских фраз.
Затем сравниваем Anadil и переводчики; после выбора профиля — настоящий CLI прогон
собственного видео 30–60 секунд. Не переходить к 15/90 минутам до стабилизации.

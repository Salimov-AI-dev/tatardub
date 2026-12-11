# TatarDub AI

Сервис автоматического дубляжа с русского на литературный татарский.
**v0.0.1: первая лабораторная итерация. Веб-сервиса и полного pipeline пока нет.**

Сейчас работают CLI диагностики окружения и проверки видеопотоков; рядом находится
лаборатория реального татарского TTS. Приоритет — качество, измерения и чистые лицензии.

```powershell
uv sync --frozen
uv run --frozen tatardub doctor
uv run --frozen tatardub probe C:\path\clip.mp4
uv run --frozen pytest
```

Для probe требуется отдельно установить FFprobe; контейнер в `../tatardub-infra`
сейчас выполняет только unit-тесты и FFprobe не содержит.
Пошаговое развитие: [ROADMAP](docs/ROADMAP.md). Текущее состояние:
[PROJECT_STATUS](PROJECT_STATUS.md). Первый просмотр: [REVIEW](docs/REVIEW.md).

Локальные репозитории: `tatardub` — приложение, `tatardub-lab` — модели,
`tatardub-infra` — контейнеры. Удалённые репозитории пока не созданы.

# Project status

2026-12-11. Текущая итерация: 0.0.2 (качество TTS). Основное ядро — пакет 0.0.1,
лаборатория — 0.0.2. Полный v0.0 и веб-MVP ещё не завершены.

Сохранены три локальных репозитория, архитектура, лицензии, CLI doctor/probe,
provider contracts и изолированный CPU test image. Основное ядро ранее прошло
18 pytest на Windows и Linux Docker. GPU/FFmpeg real video pipeline не проверен.

Владелец оценил MMS на 6/10, указал на потерю букв/цифр, ударения и роботизированность.
Аудит выявил удаление букв tokenizer в 19/32 фраз. Добавлены отказ на потерю букв,
нормализация чисел/времени, два локальных голоса Silero CIS Base Nostress и защита
PCM16 от цифрового перегруза. Реально сгенерированы 64 новых WAV, 59 lab pytest прошли.
Подробнее: docs/TTS_QUALITY.md и docs/BENCHMARKS.md. Новое качество носителем ещё не оценено.

Проверка владельцем: ../tatardub-lab/results/silero-v5-review/comparison.html.
Начать с tt23 (Рәхмәт), tt22 (югалттыңмы), затем букв и чисел.
Следом: выбрать/доработать голос; если Silero недостаточен — IS2AI/Piper или Anadil;
затем сравнение переводчиков и реальный CLI дубляж собственного видео 30–60 секунд.

Запуск ядра: `uv sync --frozen`; `uv run --frozen tatardub doctor`; `uv run --frozen pytest`.
Лаборатория: из tatardub-lab выполнить `uv run --frozen tatardub-compare --output results/new-run`.
Нужны ранее загруженные веса либо `uv run --frozen python scripts/fetch_silero.py`.
Docker: из infra `docker compose -f compose.cpu-test.yml run --build --rm core-tests`.
Windows bootstrap: docs/DEVELOPMENT.md; лабораторные команды: ../tatardub-lab/README.md.

Нет web/API/DB/queue/storage, авторизации, budget enforcement, TTL и recovery.
Полноценная нормализация дат/дробей/морфологии ещё не реализована. Никаких серверов
не арендовано, платных API нет, GitHub remotes не созданы, удалённый CI не запускался.

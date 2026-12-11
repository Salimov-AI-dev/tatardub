# Project status

2026-12-11. Текущая итерация: 0.0.4 (перевод диалогов). Основное ядро — пакет 0.0.1,
лаборатория — 0.0.4. Полный v0.0 и веб-MVP ещё не завершены.

Владелец не услышал улучшений от настройки живости и выбрал исходную Альбину,
speech_rate=1.0. Работа над выразительностью отложена. Подготовлены локальные
переводчики NLLB-600M и Qwen3.5-4B Q4_K_M, строгая привязка реплик и workflow
сравнения. 90 tooling tests прошли. Веса ещё скачиваются; реальный перевод пока
не объявлен выполненным. Текущий статус — ../tatardub-lab/results/dialogue-translation-review/workflow.json.
Методика: docs/TRANSLATION_QUALITY.md. Следом — фактический прогон и оценка владельца.

История предыдущей итерации:

Сохранены три локальных репозитория, архитектура, лицензии, CLI doctor/probe,
provider contracts и изолированный CPU test image. Основное ядро ранее прошло
18 pytest на Windows и Linux Docker. GPU/FFmpeg real video pipeline не проверен.

Владелец оценил MMS на 6/10, указал на потерю букв/цифр, ударения и роботизированность.
Аудит выявил удаление букв tokenizer в 19/32 фраз. Добавлены отказ на потерю букв,
нормализация чисел/времени, два локальных голоса Silero CIS Base Nostress и защита
PCM16 от цифрового перегруза. Реально сгенерированы 64 новых WAV, 59 lab pytest прошли.
Владелец оценил Silero на 9/10, выбрал Альбину основным голосом. Осталась некоторая
роботизированность, особенно в tt24 «Юк.» и tt25 «Әйдә!». Отдельные оценки каждому
голосу и каждому языковому явлению не выставлялись.
Подробнее: docs/TTS_QUALITY.md и docs/BENCHMARKS.md.

Проверка владельцем: ../tatardub-lab/results/silero-prosody-review/comparison.html.
20 новых WAV: исходный/быстрый/медленный вариант и полное предложение для tt24/tt25,
плюс контроль tt23/tt22. Восемь исходных/контрольных WAV совпали с прошлыми побайтно.
71 lab pytest passed, ruff и lock check прошли; все 20 WAV перечитаны и проверены.
Новые варианты пока не оценены. Настройки основной озвучки сохранены.
Следом: краткая оценка A/B/C/D, затем сравнение переводчиков на коротких диалогах
и реальный CLI дубляж собственного видео 30–60 секунд.

Запуск ядра: `uv sync --frozen`; `uv run --frozen tatardub doctor`; `uv run --frozen pytest`.
Лаборатория: из tatardub-lab выполнить `uv run --frozen tatardub-compare --output results/new-run`.
Нужны ранее загруженные веса либо `uv run --frozen python scripts/fetch_silero.py`.
Docker: из infra `docker compose -f compose.cpu-test.yml run --build --rm core-tests`.
Windows bootstrap: docs/DEVELOPMENT.md; лабораторные команды: ../tatardub-lab/README.md.

Нет web/API/DB/queue/storage, авторизации, budget enforcement, TTL и recovery.
Полноценная нормализация дат/дробей/морфологии ещё не реализована. Никаких серверов
не арендовано, платных API нет, GitHub remotes не созданы, удалённый CI не запускался.

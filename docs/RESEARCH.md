# Предварительный аудит — 11 декабря 2026

Проверены публичные страницы, GitHub API (HEAD, дата коммита, лицензия), деревья исходников
и выбранные реализации. Это не end-to-end испытания чужих проектов. Машинный снимок:
`../../tatardub-lab/research/upstream-2026-12-11.json`. Даты ниже — HEAD commit, не релиз.

| Проект | HEAD date / лицензия кода | Что найдено | Вывод |
| --- | --- | --- | --- |
| [Voxa](https://github.com/akshinmrv/Voxa) | 2026-12-02 / MIT | Windows/CLI/Docker, Whisper, несколько TTS и переводчиков; изучены описание и дерево | Источник архитектурных идей, татарский и облачная безопасность не проверены |
| [dublaro](https://github.com/dngrs-dev/dublaro) | 2026-09-24 / MIT | В исходниках адаптеры Piper, pyannote, Demucs, Ollama; прочитан реальный subprocess Piper | Подходит для сравнения CLI; наличие fake adapters требует проверки выбранного профиля |
| [OpenDub](https://github.com/estebanstifli/OpenDub) | 2026-10-10 / MIT | Avalonia/.NET, модельные спецификации и отдельные licenses IndexTTS/Qwen/llama.cpp | Desktop продукт, не основа облачного сервиса |
| [PolyDub](https://github.com/himanishpuri/PolyDub) | 2026-07-12 / лицензия не обнаружена в API/дереве | Прочитан TTS: реальный Coqui XTTS-v2, cache WAV, принудительный legacy pickle load | Не копировать без выяснения прав; татарская речь не подтверждена |
| [open-dubbing](https://github.com/Softcatala/open-dubbing) | 2025-07-08 / Apache-2.0 | Прочитан реальный NLLB provider, есть переводные тесты | Лицензия кода не снимает NC весов |

Все пять репозиториев существуют и не помечены archived на момент API-снимка.
Наличие исходников подтверждает реализацию конкретного вызова, но не качество и работоспособность всей цепочки.

Дополнительные кандидаты:
[SoniTranslate](https://github.com/R3gm/SoniTranslate) — Apache-2.0, HEAD 2026-08-29,
есть модули сегментации, MDX, перевода, TTS; сочетает локальные и внешние движки.
[VideoLingo](https://github.com/Huanshere/VideoLingo) — Apache-2.0, HEAD 2026-11-13,
есть pipeline, перевод и TTS backends, включая платные; не брать default без проверки.
[PersoDub](https://github.com/stronghamjji/PersoDub) — AGPL-3.0, HEAD 2026-11-24,
есть Qwen, Demucs/RoFormer и web/API; сетевой copyleft требует отдельной оценки.
Ни один из этих проектов не доказал качество русского→татарского в наших тестах.

Решение: [ADR 0001](adr/0001-modular-core.md). Полный аудит зависимостей каждого проекта
не выполнен, поскольку исходники не включены в продукт.

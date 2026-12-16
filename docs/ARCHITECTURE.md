# Архитектура

Локальная версия 0.1.0a2 хранит файлы на диске и запускает один отдельный
процесс обработки. См. [ADR 0004](adr/0004-local-dubbing-prototype.md) и
[ADR 0005 о работе со смешанной дорожкой](adr/0005-mixed-soundtrack.md).

План целевой системы, не перечень уже реализованных возможностей.

Browser → reverse proxy → FastAPI → PostgreSQL; очередь Celery/Redis сообщает ID задачи.
Worker читает только свои разрешённые S3-объекты, сохраняет этапы и отправляет результат.
Browser получает короткоживущие signed URLs только после проверки владельца.
Большие файлы загружаются multipart напрямую в S3, не в память API.

Web server: React/Vite, API, PostgreSQL, Redis, админка. GPU server: Python/PyTorch,
FFmpeg, постоянный model cache, временная рабочая папка. Связь между серверами VPN/TLS;
PostgreSQL/Redis не публикуются наружу. Несколько workers допускаются, concurrency=1 на GPU.

Ядро: MediaEngine; Separation/ASR/Alignment/Diarization/Translation/TTS/VoiceConversion
providers; TimingEngine, AudioMixer, ModelManager, ExportEngine. Сейчас реализован
только metadata probe MediaEngine и контракты провайдеров; лабораторный TTS вынесен отдельно.

Состояния: uploaded → queued → processing → completed/failed/cancelled; TTL → expired.
План восстановления: lease + heartbeat + fencing token в БД, уникальный ключ этапа
(job/input hash/provider/revision/config), immutable результат и атомарная фиксация ссылки.
Повторная доставка Celery не должна повторно выполнять завершённые этапы.
Текущий локальный benchmark атомарно заменяет отчёт, но не является этой очередью.

Бюджет: резервирование ожидаемой стоимости в транзакции перед выдачей lease; расчёт
факта и освобождение резерва после этапа. Исчерпанный бюджет оставляет задачу queued.

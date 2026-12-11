# Безопасность

Сейчас только локальные CLI; публичного API нет. FFprobe получает argv без shell,
ограничение размера/длительности, timeout и whitelist file/pipe. Это не sandbox:
веб-worker должен обрабатывать недоверенное видео в отдельном контейнере с ограничениями
CPU/RAM/PID/диска, read-only rootfs и без сети на media-этапе.

Не принимать произвольные URL. Не использовать названия пользователя как storage key.
Сервисные UUID, проверки владельца на каждой операции, TTL 48 часов, приватный S3,
multipart quotas и прерывание незавершённых загрузок. Логи без токенов и содержимого реплик.

Нужны до закрытого web-MVP: приглашения, rate limits, file signature/media checks,
DB транзакции, idempotency, секреты вне Git, cancellation, disk quotas, audit ownership.
Нужны до public: account verification, abuse controls, security review и retention jobs.
Ограничение subprocess протоколов не предотвращает все уязвимости парсеров FFmpeg.

# Deployment

Сервис ещё не готов к развёртыванию. Сейчас доступны только local CLI и CPU unit-test image.
Команда проверки: из `../tatardub-infra` —
`docker compose -f compose.cpu-test.yml run --build --rm core-tests`.

Перед web/GPU deployment: авторизация, S3 ownership/TTL, очередь с leases, бюджеты,
TLS/VPN, миграции, backup/restore, healthchecks, secrets и licence allowlist.
На web публикуется только HTTPS reverse proxy. Worker ходит через private network.
Публичный frontend не получает ключи S3/DB/Redis. Docker socket нигде не передаётся.

GPU образ выбирается после подтверждения моделей. Faster-whisper требует CUDA 12/cuDNN 9
для современных CTranslate2: [официальная документация](https://github.com/SYSTRAN/faster-whisper#gpu).
Наличие driver 610.88 не подтверждает совместимость конкретных wheels и контейнерного runtime.
Никаких серверов не арендовано; провайдер и тарификация пока не выбраны.

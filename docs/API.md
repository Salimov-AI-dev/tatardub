# API

В v0.0.1 HTTP API ещё нет. CLI: `tatardub doctor`, `tatardub probe <local-video>`.

План v0.2: create upload / multipart complete; create job; list/get owned jobs;
cancel/delete; signed result download; worker lease/heartbeat/stage commit.
API возвращает stage/progress и фактическую очередь; ETA только после накопления статистики.
Детальная OpenAPI-схема появится вместе с реализацией, не выдаётся за работающий endpoint.

# API

## Локальная студия 0.1.0a1

Базовый адрес `http://127.0.0.1:8765`. Сеанс задаёт cookie td_owner.
Для изменений требуется заголовок `X-TatarDub: local`.

- `GET /api/config` создаёт сеанс и возвращает состояние обработчика и примера.
- `POST /api/clips` принимает бинарное тело файла потоком. Для встроенной сцены
  используется `?sample=true`. В ответе идентификатор, длительность и дорожки.
- `POST /api/clips/{id}/start` принимает JSON с полями track, background
  (номер потока или null), speakers (0 для авто, 1–6 вручную), consent (true).
- `GET /api/clips/{id}` возвращает этап, прогресс, реплики и результат.
- `GET /api/clips/{id}/file/{name}` отдаёт input, dub.mp4, dub.wav,
  subtitles.srt или progress.json текущего владельца.
- `DELETE /api/clips/{id}` останавливает задачу и удаляет локальную копию.

План v0.2: create upload / multipart complete; create job; list/get owned jobs;
cancel/delete; signed result download; worker lease/heartbeat/stage commit.
API возвращает stage/progress и фактическую очередь; ETA только после накопления статистики.
Детальная OpenAPI-схема появится вместе с реализацией, не выдаётся за работающий endpoint.

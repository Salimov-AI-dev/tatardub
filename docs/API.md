# API

При наличии комплекта VoXtream3 в `voice_modes` появляется `voxtream`.
В запросе запуска задайте `voice_mode` равным `voxtream`. Для этого режима
нужны согласие и установленный переводчик Hy-MT3. В отчёте поле
`turns[].voice_model` содержит `VoXtream3`.

При автоматическом сопоставлении через ERes2NetV2 поле `turns[].activity_slot`
хранит предварительный номер канала в рамках задания. Для синтеза и отображения
используется итоговый `turns[].speaker`. Номера независимы между заданиями.

## Одновременная речь в новых локальных заданиях

При `speakers: 0` число голосов определяется автоматически. Формат запроса прежний.
В отчёте появились этапы `diarize`, `overlap` и поле `diarization`.
При использовании Nemotron массив `overlap_regions` содержит начало и конец
расширенного окна в секундах, `tracks` и `status` (separated, uncertain или
unsupported). Для разделённых реплик `turns[].separated` истинно. Времена
пересекаются. У использованных образцов `reference_source` принимает значения
solo, stem или mixed. Каналы и голосовые векторы не входят в JSON.

## Локальная студия 0.1.0a3

Базовый адрес `http://127.0.0.1:8765`. Сеанс задаёт cookie td_owner.
Для изменений требуется заголовок `X-TatarDub: local`.

- `GET /api/config` создаёт сеанс и возвращает состояние обработчика и примера,
  а также доступные `voice_modes`. Старый сервер без этого поля скрывает пробы.
- `POST /api/clips` принимает бинарное тело файла потоком. Для встроенной сцены
  используется `?sample=true`. В ответе идентификатор, длительность и дорожки.
- `POST /api/clips/{id}/start` принимает JSON с полями track, background
  (номер отдельного потока без речи или null для автоматического разделения),
  speakers (0 для авто, 1–6 вручную), consent (true) и необязательное
  `voice_mode` (`classic` по умолчанию для API, `profile`, `anadil` или `seed`).
  Интерфейс выбирает `anadil`, если доступны соответствующие модели.
- `GET /api/history` возвращает готовые ролики текущего сеанса в пределах
  48 часов, включая идентификатор, время, длительность и режим.
- `GET /api/clips/{id}` возвращает этап, прогресс, реплики и результат.
  В отчёте schema 3: `voice_mode`, `experimental_holds`, в режиме `profile`
  этап `audition`, массив `voices` содержит `reference_turns` (с нуля),
  `audition`, `carrier` и причины проверки в `review`. Сохранены поля schema 2:
  `background_mode` (для веба `mdx-voc-ft` или `dedicated`),
  `background_gain`, при разделении `chunks_done` и `chunks_total`. В `turns`
  есть `words` с таймкодами, `tempo` (коэффициент atempo), опциональный
  `synthesis_rate` и `hold`. Поле `hold.extra` — запрос в секундах, `hold.applied`
  — фактическое удлинение при синтезе, отсутствует при нехватке времени.
  `hold.index` отсчитывается от нуля по `spoken_tt`, не по тексту субтитров.
- `GET /api/clips/{id}/file/{name}` отдаёт input, dub.mp4, dub.wav,
  subtitles.srt или progress.json текущего владельца.
- `DELETE /api/clips/{id}` останавливает задачу и удаляет локальную копию.

План v0.2: create upload / multipart complete; create job; list/get owned jobs;
cancel/delete; signed result download; worker lease/heartbeat/stage commit.
API возвращает stage/progress и фактическую очередь; ETA только после накопления статистики.
Детальная OpenAPI-схема появится вместе с реализацией, не выдаётся за работающий endpoint.

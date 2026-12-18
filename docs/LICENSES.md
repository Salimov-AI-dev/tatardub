# Лицензии и допуск

[VoXtream3](https://huggingface.co/herimor/voxtream3) распространяется
по CC BY-NC 4.0. Требуется согласие на генерацию речи человека.
Профиль ограничен локальным исследованием. Публичный запуск требует отдельной
проверки условий модели, кодека Mimi, ReDimNet2 и поставки библиотеки eSpeak NG.

ERes2NetV2 из релиза sherpa-onnx используется локально.
До публичного применения требуется отдельная проверка условий на веса
3D-Speaker, исходные данные и экспорт в ONNX. См. [модели](MODELS.md).

Комплект для [одновременной речи](MODELS.md) ограничен локальным исследованием.
OpenMDW 1.1 для исходной модели NVIDIA и отметки Apache-2.0 в карточках
SepFormer требуют отдельной проверки условий конвертаций, исходных весов
и обучающих данных до публичного сервиса.

Предварительная техническая проверка; это не завершённый юридический аудит.
В public production пока не допущена ни одна модель.

Для закрытого локального режима GPU используются
[Systran faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3)
(MIT), [экспорт YAMNet](https://huggingface.co/mydubber-org/yamnet-onnx)
(Apache-2.0) и сборка [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)
с Vulkan (MIT). Бинарная сборка PyTorch CUDA содержит отдельные зависимости
NVIDIA. Проверка прав на распространение GPU runtime и датасетов для публичного
запуска остаётся открытой. Файлы устанавливаются локально.

Для [отдельной проверки](QUALITY_TRIAL.md) от 18 декабря 2026 года зафиксированы
лицензии в карточках [Hy-MT3-7B GGUF](https://huggingface.co/tencent/Hy-MT3-7B-GGUF)
и [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0), а также
[Anadil Tatar TTS](https://huggingface.co/Anadilorg/Anadil_Tatar_TTS) (MIT).
Код [VoxCPM](https://github.com/OpenBMB/VoxCPM) распространяется по Apache-2.0.
Права на корпус одного диктора, на голоса и на выдачу результатов в публичном
сервисе требуют отдельной проверки. Исследование остаётся локальным.
Ограничения NLLB, Silero и Seed-VC продолжают применяться к контрольным записям.

Прямой синтез, локальное исследование (17 декабря 2026 года):

- В [карточке автора OmniVoice](https://huggingface.co/k2-fsa/OmniVoice#license)
  для кода указана Apache-2.0, для обученных весов — CC-BY-NC в связи с данными
  обучения, включая Emilia. Пометки Apache-2.0 в производных ONNX-экспортах
  не считаем разрешением на свободное использование исходных весов.
- В [манифесте](../prototype/fetch_direct.py) зафиксированы
  [модель и словарь](https://huggingface.co/gluschenko/omnivoice-onnx/tree/4d4bb31790c2de902de0d19645fd13cf2d71a88b)
  и [экспорт кодека Higgs](https://huggingface.co/onnx-community/OmniVoice-Onnx/tree/a7be7c65cc118137683f49eff0f80fdf9d5b5dbf/audio_tokenizer).
  Не допускать в публичный сервис до отдельной проверки весов, условий кодека,
  базовой модели, данных обучения и предоставления результатов пользователям.

Голосовые пробы 0.1.0a3 (17 декабря 2026 года). Веб-режим переиспользует
имеющиеся веса. Дополнительные модели только для отдельного локального сравнения:

- [Seed-VC](https://github.com/Plachtaa/seed-vc) и
  [экспорт Moonbox FP16](https://huggingface.co/moonbox-dev/Seed-VC-v2-ONNX)
  с пометкой GPL-3.0. В [манифесте](../prototype/fetch_seed.py) только графы
  и матрица фильтров. Перед публичным применением нужна проверка составляющих
  (ASTRAL, HuBERT, CAM++, BigVGAN), данных обучения и условий распространения.
- [Карточка WavLM Base Plus SV](https://huggingface.co/microsoft/wavlm-base-plus-sv)
  отсылает к [UniSpeech LICENSE](https://github.com/microsoft/UniSpeech/blob/main/LICENSE)
  (CC BY-SA 3.0). Указано дообучение на VoxCeleb1. Веса и права на данные
  проверять отдельно. [Манифест](../prototype/fetch_verifier.py).
- Опциональный [DirectML EP](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)
  установлен отдельно от рабочего окружения CPU и не распространяется в Git.

Разделение звука в 0.1.0a2 (17 декабря 2026 года): дополнительно 74 083 225 байт,
ревизии, размер и SHA-256 в [fetch.py](../prototype/fetch.py).

- [Зеркало MDX](https://huggingface.co/aaatmy/uvr-mdx-net-onnx) относит именно
  `UVR-MDX-NET-Voc_FT.onnx` к MIT и указывает авторов Anjok07 и aufr33.
  [Актуальное пояснение UVR](https://github.com/Anjok07/ultimatevocalremovergui#license)
  ограничивает лицензию кода самим кодом. До публичного использования нужны
  подтверждение условий конкретных весов и проверка данных обучения.
- [TIGER-DnR](https://huggingface.co/JusperLee/TIGER-DnR) и
  [ONNX INT8 от audiojs](https://huggingface.co/audiojs/tiger-dnr) указывают
  Apache-2.0 для весов. Экспорт объединяет три сети и меняет представление весов.
  Не завершена проверка лицензий записей Divide and Remaster v1 (FMA, FSD50K).

Обе модели используются только для локального исследования.

Для локального прототипа 0.1.0a1 манифест файлов и хешей в
[fetch.py](../prototype/fetch.py). Новые веса занимают около 644 МБ.
Карточки [Whisper Small CT2](https://huggingface.co/Systran/faster-whisper-small)
и [OpenVoice V2 ONNX](https://huggingface.co/OpenVoiceOS-Model-Exports/openvoice-v2)
указывают MIT. Проверены [исходный OpenVoice](https://github.com/myshell-ai/OpenVoice),
[WeSpeaker](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM)
и [ONNX-экспорт](https://huggingface.co/onnx-community/wespeaker-voxceleb-resnet34-LM)
с пометкой CC BY 4.0 для модели говорящих. Права на актёрские голоса устанавливаются отдельно.
Зафиксированная [сборка FFmpeg](https://github.com/GyanD/codexffmpeg/releases/tag/9.0.1)
с libx264 не распространяется в Git. Перед упаковкой для третьих лиц потребуется
проверка условий распространения конкретной сборки и кодеков.

Итерация 0.0.4: локальный перевод NLLB-600M (CC-BY-NC-4.0, research-only) сравнивается
с Qwen3.5-4B Q4_K_M (базовые веса и GGUF карточка: Apache-2.0). llama.cpp — MIT,
hf-xet — Apache-2.0. Точные файлы/хеши и ссылки: TRANSLATION_QUALITY.md и manifests
лаборатории. Датасеты обучения отдельно не загружались; полный аудит их происхождения
не выполнен. Публичный допуск не следует из успешного локального benchmark.

Дополнение 0.0.2: Silero CIS Base Nostress имеет отдельную MIT-лицензию; это не
распространяется автоматически на остальные семейства Silero. Notice сохранён в
лаборатории. У IS2AI/TatarTTS GitHub и HF указывают разные лицензии — требуется
уточнение прав конкретного архива моделей. См. TTS_QUALITY.md.

- Код MIT/Apache-2.0 обычно допускает серверное использование с сохранением notices;
  отдельно проверить зависимости, веса, обучение и условия распространения.
- MMS и NLLB: CC-BY-NC-4.0. Бесплатность сайта сама по себе не доказывает noncommercial.
  Использование сейчас ограничено локальной частной оценкой.
- F5 Tatar: метка Apache-2.0 дообучения не отменяет NC исходных F5 весов.
- Anadil: проверить конкретную версию Common Voice и права использования референса;
  MIT adapter и Apache-2.0 VoxCPM2 не являются согласием человека на клонирование.
- TatarTTS: CC-BY-4.0 с атрибуцией; для выбранного checkpoint требуется отдельная запись.
- PolyDub: разрешение на копирование не установлено. PersoDub: AGPL сетевые обязанности.
- FFmpeg: лицензия зависит от сборки. Сохранять `ffmpeg -version`, `-buildconf` и
  перечень библиотек; не распространять сборку до проверки GPL/nonfree/patent условий.

Источники и версии: [MODELS](MODELS.md), [RESEARCH](RESEARCH.md), upstream JSON лаборатории.
Перед запуском сервиса нужен manifest с полями code_license, weights_license,
base_model, dataset, voice_consent, revision, review_date, allowed_scope.

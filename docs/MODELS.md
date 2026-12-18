# Кандидаты моделей

## VoXtream3 · 19 декабря 2026 года

[VoXtream3](https://huggingface.co/herimor/voxtream3) получает текст на языке
`tt` после нормализации, коды Mimi и представление голоса ReDimNet2.
Синтез выполняется одним локальным процессом. Для каждой роли один раз
кодируется её собственный образец. Временный WAV удаляется при выходе
из синтеза. Рекомендуется от трёх секунд чистой речи. Образец короче
секунды повторяется до минимальной длительности. Это не добавляет сведений
о голосе. Сходство, татарские ударения и эмоции требуют оценки на слух.
Описание обучения и ограничений см. в [статье](https://arxiv.org/abs/2612.07804).
Закреплённые версии и контрольные суммы — в `prototype/fetch_voxtream.py`.

## Идентификация ролей · 19 декабря 2026 года

В автоматическом режиме используется [ERes2NetV2](https://github.com/modelscope/3D-Speaker)
из [релиза sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models).
Файл, размер и SHA-256 закреплены в `prototype/fetch_roles.py`.
Входом служат 80 логарифмических мел-полос на частоте 16 кГц с вычитанием
среднего. ONNX Runtime исполняет модель локально на CPU.

Nemotron даёт интервалы активности. При наличии минимум двух подходящих
реплик ERes2NetV2 группирует их по тембру независимо от номера канала.
Для группировки нужны сольные фрагменты от 1,45 с, покрывающие не менее
60% реплики. Средняя косинусная дистанция 0,36 служит экспериментальной
границей. Остальные реплики сопоставляются с найденными профилями.
Каждый канал разделённой сцены получает отличную от других каналов роль.
До восьми ролей. Векторы в отчёт не записываются.

## Разделение ролей в локальном режиме

[Нейросеть NVIDIA](https://huggingface.co/nvidia/Nemotron-3-Diarization)
используется через [сторонний ONNX-экспорт](https://huggingface.co/NealCaren/Nemotron-3-Diarization-ONNX).
[WHAMR 16 кГц](https://huggingface.co/codebucketsolutions/sepformer-whamr16k-onnx)
и [Libri3Mix](https://huggingface.co/codebucketsolutions/sepformer-libri3mix-onnx)
разделяют два и три источника соответственно. Версии и SHA-256 закреплены
в `prototype/fetch_cast.py`. [Решение](adr/0006-polyphony.md).

18 декабря 2026 года. В [независимой проверке](QUALITY_TRIAL.md) участвуют
[Hy-MT3-7B Q4_K_M](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) для перевода
и [VoxCPM2 с адаптером Anadil](https://huggingface.co/Anadilorg/Anadil_Tatar_TTS)
для синтеза по русскому образцу. У адаптера обучающий корпус из 30 041 записи
одного диктора. Сохранность тембра других персонажей проверяем отдельно.
Настройки [переводчика](https://github.com/Tencent-Hunyuan/Hy-MT3) и результаты
фиксируются до ручной редактуры.

17 декабря 2026 года. В локальной студии реализован OpenVoice V2 с обычным
подбором и с голосовыми пробами. Для разрешённого исследования отдельно
проверены Seed-VC v2, WavLM Base Plus SV и [прямой синтез OmniVoice](DIRECT_TTS.md).
См. [методику](VOICE_MATCH.md),
[результаты](BENCHMARKS.md) и [ограничения](LICENSES.md).

Состояние: предварительное исследование 2026-12-11. Производственный профиль не выбран.
Текущий эксперимент перевода: NLLB-600M и Qwen3.5-4B Q4_K_M через llama.cpp;
см. [TRANSLATION_QUALITY](TRANSLATION_QUALITY.md). Основной голос для тестов — исходная Альбина.
Обновление после оценки владельца: MMS теряет татарские буквы; добавлены два реальных
голоса Silero CIS Base и найден архив Piper IS2AI. Подробности и новые ограничения:
[TTS_QUALITY](TTS_QUALITY.md). Таблица ниже сохраняет первоначальный обзор кандидатов.
Неизмеренные VRAM, скорость и качество не подменяются числами из чужого оборудования.

| Этап | Кандидаты и первичные источники | Решение/ограничение |
| --- | --- | --- |
| ASR | [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [large-v3](https://huggingface.co/openai/whisper-large-v3), [turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | Начать small/int8 CPU и turbo, сравнить русский WER и таймкоды на своих диалогах |
| ASR/alignment | [WhisperX](https://github.com/m-bain/whisperX), [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) | Qwen 0.6B/1.7B и отдельный aligner — современные альтернативы; русский заявлен, локальная точность не измерена |
| Separation | [Demucs](https://github.com/facebookresearch/demucs), [BS/Mel-Band RoFormer, MDX](https://github.com/ZFTurbo/Music-Source-Separation-Training) | Музыкальный vocals stem не равен диалогам фильма. Сначала готовая M&E; checkpoint и его лицензию выбирать отдельно |
| Diarization | [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1), [NeMo](https://github.com/NVIDIA/NeMo) | Community-1 CC-BY-4.0, gated условия; допускает локальный запуск. Говорящий ≠ персонаж, нужен редактор |
| Translation | [NLLB-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | `rus_Cyrl` → `tat_Cyrl`, CC-BY-NC-4.0, только research baseline |
| Translation | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), [llama.cpp](https://github.com/ggml-org/llama.cpp) | Кандидат quantized local LLM; контекст и длительность проверять носителем, не считать multilingual гарантией татарского |
| Translation | [Tweety Tatar](https://huggingface.co/Tweeties/tweety-tatar-hydra-base-7b-v24a), [TATlit](https://huggingface.co/yasalma/TATlit) | Специализированные кандидаты; у Tweety есть ограничение базовой модели, TATlit base LM не готовый переводчик |
| TTS | [MMS Tatar](https://huggingface.co/facebook/mms-tts-tat) | 145 МБ safetensors, обычный TTS без reference voice; private CPU baseline, NC |
| TTS | [Anadil](https://huggingface.co/Anadilorg/Anadil_Tatar_TTS) | LoRA 72 МБ + VoxCPM2 около 4.96 ГБ. MIT adapter, Apache-2.0 base. Карточка рекомендует ~9 ГБ памяти FP32; GTX 6 ГБ требует отдельного теста. Примеры автора in-training |
| TTS | [TatarTTS](https://github.com/IS2AI/TatarTTS) | Это прежде всего датасет и исследовательский проект CC-BY-4.0; лицензию конкретных checkpoint проверять отдельно |
| TTS | [F5 Tatar](https://huggingface.co/yasalma/f5-tts-finetuned-tt) | Card Apache-2.0, но [F5 base](https://github.com/SWivid/F5-TTS#license) NC. Публичный допуск заблокирован до выяснения |
| TTS | [Piper catalog](https://huggingface.co/rhasspy/piper-voices/blob/main/voices.json) | В проверенном каталоге голос `tt` не найден. Поддержка `tt` фонемизатором не означает готовые татарские веса |
| VC | [kNN-VC](https://github.com/bshall/knn-vc), [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), [Seed-VC](https://github.com/Plachtaa/seed-vc) | Отдельное преобразование тембра после TTS; отключено до согласий и проверки checkpoint |

Научный фон: [Turkic multilingual TTS](https://arxiv.org/abs/2305.15749),
[MMS](https://arxiv.org/abs/2305.13516), [F5-TTS](https://arxiv.org/abs/2410.06885).
Сравнимость этих исследований с кинодиалогами и литературным татарским не установлена.

Для дальнейшего допуска: фиксировать model SHA, входной корпус, dtype/device,
пиковую RAM/VRAM, RTF, ошибки, точность имён, эмоции, длительность и человеческую оценку.
Cross-lingual cloning не подтверждён для наших материалов.

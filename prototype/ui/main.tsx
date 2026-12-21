import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowRight,
  AudioLines,
  Captions,
  Check,
  ChevronRight,
  CircleAlert,
  Clapperboard,
  Download,
  Film,
  HardDrive,
  LoaderCircle,
  Music2,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  UploadCloud,
  UsersRound,
  Waves,
} from "lucide-react";
import "./style.css";

type ModelProgress = {age: number | null; models: {key:string;done:number;total:number;ready:boolean}[]};
const modelNames: Record<string,string> = {hy30:"Hy-MT3 · 30B · перевод",tt:"Whisper · татарская речь",emotion:"Wav2Vec2 · эмоции",qwen:"Qwen3-ASR · русская речь",parakeet:"Parakeet · сверка слов"};
const gb = (n:number) => (n/1e9).toLocaleString("ru-RU",{minimumFractionDigits:2,maximumFractionDigits:2});
function ModelPanel({data}:{data:ModelProgress}) {
  const done=data.models.reduce((s,m)=>s+m.done,0);
  const total=data.models.reduce((s,m)=>s+m.total,0);
  const ready=data.models.every(m=>m.ready);
  return <section className="modelPanel" aria-label="Загрузка моделей">
    <div><b>{ready?"Модели установлены":"Загрузка моделей"}</b><b>{gb(done)} из {gb(total)} ГБ · {(100*done/total).toFixed(1).replace(".",",")}%</b></div>
    <progress max={total} value={done} aria-label="Скачано всего" />
    <div className="modelRows">{data.models.map(m=><div key={m.key}>
      <small>{modelNames[m.key]}</small>
      <progress max={m.total} value={m.done} aria-label={modelNames[m.key]}/>
      <small>{m.ready?"Готово":m.done===m.total?"Проверка файлов":gb(m.done)+" / "+gb(m.total)+" ГБ"}</small>
    </div>)}</div>
    {!ready && <small>{data.age===null?"Ожидание загрузки":("Последний блок записан "+data.age+" с назад")}. Обновление каждые 5 с. Закрытие страницы не прервёт загрузку.</small>}
  </section>;
}
type Track = {
  index: number;
  language: string | null;
  channels: number;
  codec: string;
};
type Meta = {
  id: string;
  sample: boolean;
  duration: number;
  size: number;
  tracks: Track[];
};
const feelings: Record<string,string> = {anger:"Злость", sadness:"Грусть", happiness:"Радость", enthusiasm:"Воодушевление", fear:"Страх", disgust:"Отвращение", neutral:"Спокойно"};
type Line = {
  emotion?: string;
  attempts?: number;
  speech_match?: number;
  heard_tt?: string;
  separated?: boolean;
  reference_source?: "solo" | "mixed" | "stem";
  speaker?: number;
  start: number;
  ru: string;
  initial_ru?: string;
  tt?: string;
  timing_warning?: boolean;
  sync_error_ms?: number;
  conversion_fallback?: string;
  conversion_attempts?: number;
  warnings?: string[];
  hold?: { vowel: string; applied?: number };
};
type VoiceMode = "voxtream" | "classic" | "profile" | "anadil" | "anadil_plus" | "seed";
const modeNames: Record<VoiceMode, string> = {
  anadil_plus: "Anadil · голоса персонажей",
  anadil: "Anadil · прямой синтез",
  voxtream: "VoXtream3 · с интонацией",
  seed: "Seed-VC · перенос тембра",
  profile: "OpenVoice · с подбором",
  classic: "OpenVoice · обычный",
};
type Progress = {
  diarization?: string;
  overlap_regions?: { start: number; end: number; tracks: number; status: string }[];
  asr_model?: string;
  review_models?: string[];
  unsupported_words?: {start:number;end:number}[];
  translator?: string;
  large_translation_fallback?: string;
  asr_device?: string;
  translation_device?: string;
  tts_device?: string;
  conversion_device?: string;
  review_device?: string;
  cache_hit?: "analysis" | "takes" | "complete";
  original_events?: {start:number;end:number}[];
  meta: Meta;
  status: string;
  stage?: string;
  stages?: Record<string, number>;
  model_times?: Record<string, { seconds: number; calls: number }>;
  paired_turns?: number;
  progress?: number;
  message?: string;
  voice_mode?: VoiceMode;
  voices?: { speaker: number; seconds: number; review?: string[] }[];
  turns?: Line[];
  elapsed?: number;
  chunks_done?: number;
  chunks_total?: number;
  background_mode?: "tiger-dnr" | "mdx-voc-ft" | "dedicated";
};
const stages: Record<string, string> = {
  prepare: "Проверяем видео и модели",
  separate: "Отделяем речь от музыки и эффектов",
  diarize: "Определяем, кто и когда говорит",
  overlap: "Разделяем одновременную речь",
  recognize: "Распознаём русскую речь",
  second_asr: "Сверяем распознанные слова",
  emotion: "Анализируем интонацию и паузы",
  speakers: "Различаем голоса",
  references: "Выбираем образцы голосов персонажей",
  translate: "Переводим на татарский",
  audition: "Сравниваем голосовые пробы для каждой роли",
  speech: "Синтезируем речь",
  review: "Проверяем татарскую речь",
  retakes: "Сравниваем дубли",
  review_transfer: "Проверяем слова и интонацию после переноса тембра",
  transfer: "Переносим тембры из оригинала",
  export: "Синхронизируем и собираем MP4",
  done: "Готово",
};
const stamp = (s: number) =>
  [Math.floor(s / 60), Math.floor(s % 60)]
    .map((v) => String(v).padStart(2, "0"))
    .join(":");
const trackLabel = (t: Track) =>
  `№ ${t.index} · ${t.language === "rus" ? "Русский" : t.language === "zxx" ? "Без речи" : t.language || "Язык не указан"} · ${t.channels} кан.`;

async function api(url: string, options: RequestInit = {}) {
  const res = await fetch("/api/" + url, {
    ...options,
    headers: { "X-TatarDub": "local", ...options.headers },
  });
  const data = await res.json();
  if (!res.ok)
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "Не удалось выполнить операцию",
    );
  return data;
}
function Timing({job}: {job: Progress}) {
  const rows = Object.entries(job.stages ?? {}).filter(([,s]) => s > 0)
    .sort((a,b) => b[1] - a[1]);
  const models = Object.entries(job.model_times ?? {}).sort((a,b) => b[1].seconds - a[1].seconds);
  if (!rows.length || job.cache_hit === "complete") return null;
  const seconds = (value: number) => value < 0.1 ? "< 0,1 с" :
    value.toLocaleString("ru-RU", {minimumFractionDigits: 1, maximumFractionDigits: 1}) + " с";
  return <details className="timing">
    <summary>Время обработки по этапам</summary>
    {rows.map(([stage, time]) => <div key={stage}>
      <span>{stages[stage] ?? stage}</span><b>{seconds(time)}</b>
      <progress max={Math.max(time,job.elapsed ?? 0)} value={time} aria-label={stages[stage] ?? stage} />
    </div>)}
    {!!job.paired_turns && <small>Реплик в экспериментальном пакетном режиме · {job.paired_turns}</small>}
    {!!models.length && <details>
      <summary>Вызовы моделей</summary>
      <small>Время включает ожидание ответа. Некоторые операции идут одновременно, поэтому их время нельзя складывать.</small>
      {models.map(([name, row]) => <div key={name}>
        <span>{name} × {row.calls}</span><b>{seconds(row.seconds)}</b>
      </div>)}
    </details>}
  </details>;
}

function Devices({job}: {job: Progress}) {
  const device = (name?: string) => name === "cuda" ? "GPU" : name === "cpu" ? "CPU" : "GPU + CPU";
  if (!job.asr_device) return null;
  const scenes = job.overlap_regions ?? [];
  const unresolved = scenes.filter(r => r.status !== "separated");
  const mixed = job.turns?.filter(t => t.reference_source === "mixed").map(t => t.speaker);
  return <div className="casting">
    <b>Обработка на компьютере</b>
    {job.diarization && <small>Различение голосов · {job.diarization}</small>}
    {job.overlap_regions && job.status === "completed" && (
      <small>{scenes.length
        ? `Разделено сцен с одновременной речью · ${scenes.length - unresolved.length} из ${scenes.length}`
        : "Одновременная речь не обнаружена"}</small>
    )}
    {job.status === "completed" && unresolved.length > 0 && (
      <small>Оставили общее распознавание · {unresolved.map(r => stamp(r.start)).join(", ")}</small>
    )}
    {!!mixed?.length && <small>Нет чистого образца для голосов · {[...new Set(mixed)].join(", ")}</small>}
    <small>Распознавание · {job.asr_model?.replace("faster-whisper-", "Whisper ")} · {device(job.asr_device)}</small>
    {!!job.review_models?.length && <small>Проверка речи · {job.review_models.join(" · ")}</small>}
    {!!job.unsupported_words?.length && <small>Исключено неподтверждённых фрагментов · {job.unsupported_words.length}</small>}
    {job.translation_device && <small>Перевод · {job.translator} · {device(job.translation_device)}</small>}
    {job.large_translation_fallback && <small>Не удалось запустить 30B. Использована резервная модель 7B.</small>}
    {job.tts_device && <small>Озвучка · {device(job.tts_device)}</small>}
    {job.review_device && <small>Проверка татарской речи · {device(job.review_device)}</small>}
    {job.conversion_device && <small>Перенос тембра · {job.conversion_device === "directml+cpu" ? "GPU (DirectML) + CPU" : "CPU"}</small>}
    {job.cache_hit && <small>{job.cache_hit === "complete" ? "Использован готовый дубляж с теми же настройками" : job.cache_hit === "takes" ? "Восстановлены проверенные дубли Anadil" : "Восстановлены распознавание, голоса и перевод"}</small>}
    {!!job.original_events?.length && <small>Сохранено фрагментов без слов — {job.original_events.length}</small>}
  </div>;
}
function App() {
  const input = useRef<HTMLInputElement>(null),
    player = useRef<HTMLVideoElement>(null);
  const [clip, setClip] = useState<Meta | null>(null),
    [job, setJob] = useState<Progress | null>(null);
  const [sample, setSample] = useState(false),
    [busy, setBusy] = useState(false),
    [drag, setDrag] = useState(false);
  const [track, setTrack] = useState(0),
    [bed, setBed] = useState(-1),
    [voices, setVoices] = useState(0);
  const [mode, setMode] = useState<VoiceMode>("classic");
  const [modelData,setModelData]=useState<ModelProgress | null>(null);
  const [pending, setPending] = useState<string[]>([]);
  const [modes, setModes] = useState<VoiceMode[]>(["classic"]);
  const [history, setHistory] = useState<{
    id: string; created: number; duration: number; voice_mode: VoiceMode;
  }[]>([]);
  const [ok, setOk] = useState(false),
    [name, setName] = useState(""),
    [error, setError] = useState("");
  const [original, setOriginal] = useState(false),
    [online, setOnline] = useState(false);
  const run = job?.status === "processing" || job?.status === "queued";
  const done = job?.status === "completed";
  const base = clip ? "clips/" + clip.id : "";
  const file = (path: string) => "/api/" + base + "/file/" + path;
  function choose(meta: Meta) {
    setClip(meta);
    setTrack(
      (meta.tracks.find((t) => t.language === "rus") || meta.tracks[0]).index,
    );
    setBed(meta.sample ? (meta.tracks[1]?.index ?? -1) : -1);
    setVoices(0);
    setOk(meta.sample);
  }
  useEffect(() => {
    api("config")
      .then(async (data) => {
        setOnline(true);
        setSample(data.sample);
        setPending(data.pending_models ?? []);
        const available = (Object.keys(modeNames) as VoiceMode[]).filter(
          (m) => data.voice_modes?.includes(m),
        );
        if (available.length) {
          setModes(available);
          setMode(available[0]);
        }
        const key = localStorage.getItem("clip");
        if (key && /^[a-f0-9]{32}$/.test(key)) {
          try {
            const j: Progress = await api("clips/" + key);
            choose(j.meta);
            setJob(j);
          } catch {
            localStorage.removeItem("clip");
          }
        }
      })
      .catch(() =>
        setError("Локальный обработчик недоступен. Перезапустите TatarDub."),
      );
  }, []);
  useEffect(() => {
    if (!pending.length) return;
    let active=true;
    const update=()=>api("model-progress").then((data:ModelProgress)=>{
      if(!active)return;
      setModelData(data);
      setPending(data.models.filter(m=>!m.ready).map(m=>m.key));
    }).catch(()=>{if(active)setModelData(null);});
    void update();
    const timer=setInterval(update,5000);
    return () => {active=false;clearInterval(timer);};
  }, [pending.length]);
  useEffect(() => {
    if (!online || clip) return;
    let active = true;
    api("history").then(items => { if (active) setHistory(items); })
      .catch(() => { if (active) setHistory([]); });
    return () => { active = false; };
  }, [online, clip]);
  useEffect(() => {
    if (!base || !run) return;
    let active = true;
    const timer = setInterval(async () => {
      try {
        const d = await api(base);
        if (active) {
          setJob(d);
          setError("");
          setOnline(true);
        }
      } catch {
        if (active) {
          setOnline(false);
          setError("Ожидаем подключения к обработчику…");
        }
      }
    }, 1200);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [base, run]);
  async function act(fn: () => Promise<void>) {
    setError("");
    setBusy(true);
    try {
      await fn();
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "Не удалось выполнить действие.",
      );
    } finally {
      setBusy(false);
    }
  }
  function upload(f?: File) {
    void act(async () => {
      if (f && f.size > 400 * 1024 ** 2)
        throw new Error("Выберите отрывок до 400 МБ.");
      const m: Meta = await api("clips" + (f ? "" : "?sample=true"), {
        method: "POST",
        body: f,
      });
      choose(m);
      localStorage.setItem("clip", m.id);
      setName(f?.name || "Маяк на озере");
    });
  }
  function start() {
    void act(async () => {
      const result = await api(base + "/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          track,
          background: bed === -1 ? null : bed,
          speakers: voices,
          voice_mode: mode,
          consent: ok,
        }),
      });
      setJob(result);
    });
  }
  function newClip() {
    player.current?.pause();
    localStorage.removeItem("clip");
    setClip(null);
    setJob(null);
    setName("");
    setError("");
    setOk(false);
    setOriginal(false);
    setBed(-1);
    setVoices(0);
    setHistory([]);
  }
  function reset() {
    if (
      (done || run) &&
      !window.confirm(
        run
          ? "Остановить обработку и удалить локальную копию?"
          : "Скачали результат? Удалить локальную копию и результат?",
      )
    )
      return;
    void act(async () => {
      if (player.current) {
        player.current.pause();
        player.current.removeAttribute("src");
        player.current.load();
      }
      await api(base, { method: "DELETE" });
      newClip();
    });
  }
  const heading = done
    ? "Дубляж готов"
    : run
      ? "Создаём дубляж"
      : "Дубляж видео";
  return (
    <>
      <header>
        <div className="bar">
          <div className="brand">
            <span className="mark">
              <AudioLines size={25} strokeWidth={2.6} />
            </span>
            TatarDub
          </div>
          <div className="conn">
            <i className={online ? "on" : ""} />
            {online ? "Локальный режим" : "Подключение"}
          </div>
        </div>
      </header>
      <main>
        <div className="title">
          <h1>{heading}</h1>
          <div className="languages">
            <span>Русский</span>
            <ArrowRight size={17} />
            <span lang="tt">Татарча</span>
          </div>
        </div>
        {modelData && <ModelPanel data={modelData}/> }
        {(error || job?.message) && (
          <div className="error" role="alert">
            <CircleAlert size={20} />
            {error || job?.message}
          </div>
        )}
        <div className="workspace">
          <div className="left">
            {!clip ? (
              <>
                <button
                  disabled={busy || !online}
                  className={"drop" + (drag ? " drag" : "")}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDrag(true);
                  }}
                  onDragLeave={() => setDrag(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDrag(false);
                    const f = e.dataTransfer.files[0];
                    if (f && !busy) upload(f);
                  }}
                  onClick={() => input.current?.click()}
                >
                  <div className="wave" aria-hidden>
                    {Array.from({ length: 54 }, (_, i) => (
                      <i
                        key={i}
                        style={{
                          height:
                            12 +
                            Math.abs(Math.sin(i * 1.41)) *
                              Math.abs(Math.cos(i * 0.24)) *
                              94,
                        }}
                      />
                    ))}
                  </div>
                  <span className="icon">
                    {busy ? (
                      <LoaderCircle className="spin" />
                    ) : (
                      <UploadCloud size={34} />
                    )}
                  </span>
                  <strong>
                    {busy ? "Проверяем видео…" : "Перетащите видео сюда"}
                  </strong>
                  <span>MP4, MKV, MOV, WebM или AVI · до 2 минут и 400 МБ</span>
                  <span className="browse">Выбрать файл</span>
                </button>
                <input
                  ref={input}
                  hidden
                  type="file"
                  accept=".mp4,.mov,.webm,.avi,.mkv"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) upload(f);
                    e.target.value = "";
                  }}
                />
                {sample && (
                  <button
                    className="demo"
                    disabled={busy}
                    onClick={() => upload()}
                  >
                    <span className="poster">
                      <Play size={18} fill="white" />
                    </span>
                    <span>
                      <b>Попробовать на примере</b>
                      <small>«Маяк на озере» · два синтетических голоса</small>
                    </span>
                    <ChevronRight size={20} />
                  </button>
                )}
                {history.length > 0 && (
                  <section>
                    <h2>Готовые видео</h2>
                    <small>Хранятся на этом компьютере до 48 часов после загрузки.</small>
                    {history.map(item => (
                      <button className="demo" key={item.id} disabled={busy}
                        onClick={() => void act(async () => {
                          const saved: Progress = await api("clips/" + item.id);
                          choose(saved.meta);
                          setJob(saved);
                          localStorage.setItem("clip", item.id);
                        })}>
                        <Film size={19} />
                        <span><b>{modeNames[item.voice_mode]}</b>
                          <small>{new Date(item.created * 1000).toLocaleString("ru-RU")} · {stamp(item.duration)}</small>
                        </span>
                        <ChevronRight size={20} />
                      </button>
                    ))}
                  </section>
                )}
              </>
            ) : (
              <>
                {done && (
                  <div className="tabs">
                    <button
                      className={!original ? "active" : ""}
                      onClick={() => setOriginal(false)}
                    >
                      Татарская версия
                    </button>
                    <button
                      className={original ? "active" : ""}
                      onClick={() => setOriginal(true)}
                    >
                      Оригинал
                    </button>
                  </div>
                )}
                <video
                  ref={player}
                  key={String(done && !original)}
                  controls
                  preload="metadata"
                  src={file(done && !original ? "dub.mp4" : "input")}
                />
                <div className="file">
                  <Film size={19} />
                  <b>
                    {name || (clip.sample ? "Маяк на озере" : "Исходное видео")}
                  </b>
                  <small>
                    {stamp(clip.duration)} · {(clip.size / 1048576).toFixed(1)}{" "}
                    МБ
                  </small>
                </div>
                {done && <button className="demo" onClick={newClip} disabled={busy}>
                  <UploadCloud size={20} /> Загрузить другое видео <ChevronRight size={20} />
                </button>}
                <button className="quiet" disabled={busy} onClick={reset}>
                  <Trash2 size={16} />
                  {run
                    ? "Остановить и удалить"
                    : done
                      ? "Удалить это видео"
                      : "Удалить из студии"}
                </button>
              </>
            )}
          </div>
          <aside>
            {done ? (
              <>
                <h2>
                  <Check />
                  Результат
                </h2>
                <p>
                  Голосов — {job.voices?.length}. Реплик — {job.turns?.length}.
                  Обработка заняла {stamp(job.elapsed || 0)}.
                </p>
                {job.background_mode && (
                  <p>
                    {job.background_mode !== "dedicated"
                      ? "Музыка и эффекты выделены из общей дорожки."
                      : "Фон взят с отдельной дорожки."}
                  </p>
                )}
                {job.voice_mode && <p>{modeNames[job.voice_mode]}</p>}
                <Devices job={job} />
                <Timing job={job} />
                {job.voice_mode && job.voice_mode !== "classic" && (
                  <div className="casting">
                    <b>Образцы персонажей</b>
                    {job.voices?.map((role) => (
                      <small key={role.speaker}>
                        Голос {role.speaker} · {role.seconds.toFixed(1)} с образца
                        {role.review?.includes("short_sample")
                          ? " · мало речи"
                          : role.review?.includes("ambiguous_role")
                            ? " · проверьте сходство с другой ролью"
                            : role.review?.includes("similar_candidates")
                              ? " · оценки проб близки"
                              : ""}
                      </small>
                    ))}
                  </div>
                )}
                <a
                  className="cta"
                  href={file("dub.mp4")}
                  download="TatarDub.mp4"
                >
                  <Download />
                  Скачать MP4
                </a>
                <a className="download" href={file("dub.wav")}>
                  <Music2 />
                  Аудиодорожка WAV
                </a>
                <a className="download" href={file("subtitles.srt")}>
                  <Captions />
                  Субтитры SRT
                </a>
                <a className="download" href={file("progress.json")}>
                  <SlidersHorizontal />
                  Отчёт обработки
                </a>
                <small>
                  Голоса синтезированы. Проверьте сходство, произношение и
                  совпадение реплик с видео.
                </small>
              </>
            ) : run ? (
              <div role="status">
                <h2>
                  <LoaderCircle className="spin" />
                  Обработка
                </h2>
                <progress max={100} value={job?.progress ?? 0} />
                <b>{job?.stage ? stages[job.stage] : "Запускаем обработчик"}</b>
                {job?.turns && (job.stage === "translate" ||
                  (job.stage === "speech" && (job.voice_mode === "anadil_plus" || job.voice_mode === "anadil" || job.voice_mode === "voxtream"))) && (
                  <p>Готово реплик — {job.turns.filter(t =>
                    job.stage === "translate" ? t.tt : t.timing_warning !== undefined
                  ).length} из {job.turns.length}</p>
                )}
                {job?.stage === "separate" && job.chunks_total && (
                  <p>
                    Готово фрагментов — {job.chunks_done} из {job.chunks_total}
                  </p>
                )}
                <p>
                  Вкладку можно обновить. Оставьте локальный сервер включённым
                  до завершения.
                </p>
                {job?.voices && <p>Выделено голосов — {job.voices.length}</p>}
                {job && <Devices job={job} />}
              </div>
            ) : job?.status === "failed" ? (
              <>
                <h2>
                  <CircleAlert />
                  Обработка прервана
                </h2>
                <button className="cta" onClick={reset}>
                  <RotateCcw />
                  Начать заново
                </button>
              </>
            ) : (
              <>
                <h2>
                  <SlidersHorizontal />
                  Параметры
                </h2>
                <div className="mode">
                  <Waves />
                  <span>
                    <b>Клонирование голосов</b>
                    <small>Тембры из исходной дорожки</small>
                  </span>
                </div>
                <label>
                  Режим дубляжа
                  <select
                    value={mode}
                    onChange={(e) => setMode(e.target.value as VoiceMode)}
                  >
                    {modes.map(m => <option key={m} value={m}>{modeNames[m]}</option>)}
                  </select>
                </label>
                <small>
                  {(mode === "anadil" || mode === "anadil_plus") && pending.includes("hy30") && <strong>Пока скачивается 30B, доступен перевод 7B. </strong>}
                  {mode === "voxtream" && pending.some(k => k !== "hy30") && <strong>До завершения загрузки часть проверок недоступна. </strong>}
                  {mode === "voxtream" ? "Hy-MT3 учитывает соседние реплики. VoXtream3 использует голоса персонажей, ритм и интонацию оригинала. Для каждого героя желательно 6–10 секунд речи без других голосов."
                    : mode === "anadil_plus" ? "Hy-MT3 учитывает соседние реплики. Студия сверяет русские слова и проверяет татарскую речь до и после переноса тембра каждого героя."
                    : mode === "anadil" ? "Hy-MT3 переводит реплики. Anadil озвучивает их по образцу голоса каждого персонажа."
                    : mode === "seed" ? "Hy-MT3 переводит реплики. Seed-VC переносит тембр персонажа на речь Silero."
                    : mode === "profile" ? "NLLB и OpenVoice с автоматическим подбором голоса Silero для каждой роли."
                    : "NLLB, Silero и перенос тембра через OpenVoice."}
                </small>
                <label>
                  Число говорящих
                  <select
                    value={voices}
                    onChange={(e) => setVoices(Number(e.target.value))}
                  >
                    <option value="0">Определить автоматически</option>
                    {[1, 2, 3, 4, 5, 6].map((n) => (
                      <option key={n}>{n}</option>
                    ))}
                  </select>
                </label>
                {clip && (
                  <>
                    <label>
                      Русская дорожка
                      <select
                        value={track}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setTrack(v);
                          if (v === bed) setBed(-1);
                        }}
                      >
                        {clip.tracks.map((t) => (
                          <option key={t.index} value={t.index}>
                            {trackLabel(t)}
                          </option>
                        ))}
                      </select>
                    </label>
                    {clip.tracks.length > 1 && (
                      <label>
                        Музыка и эффекты
                        <select
                          value={bed}
                          onChange={(e) => setBed(Number(e.target.value))}
                        >
                          <option value={-1}>Выделить автоматически</option>
                          {clip.tracks
                            .filter((t) => t.index !== track)
                            .map((t) => (
                              <option key={t.index} value={t.index}>
                                {trackLabel(t)}
                              </option>
                            ))}
                        </select>
                      </label>
                    )}
                  </>
                )}
                <small>
                  {bed === -1
                    ? "Музыку и эффекты выделим из русской дорожки. На процессоре это займёт дополнительное время. Могут остаться отголоски речи."
                    : "Убедитесь, что на дорожке фона нет русских реплик."}
                </small>
                {!clip?.sample ? (
                  <label className="consent">
                    <input
                      type="checkbox"
                      checked={ok}
                      disabled={!clip}
                      onChange={(e) => setOk(e.target.checked)}
                    />
                    У меня есть права на видео и разрешение на клонирование
                    голосов.
                  </label>
                ) : (
                  <p>Для теста используются синтетические голоса.</p>
                )}
                <button
                  className="cta"
                  disabled={busy || !ok || !clip}
                  onClick={start}
                >
                  <Clapperboard size={19} />
                  Создать дубляж
                </button>
              </>
            )}
          </aside>
        </div>
        {done && (
          <section>
            <h2>
              <UsersRound />
              Реплики
            </h2>
            {job.turns?.map((t, i) => (
              <button
                key={i}
                className="line"
                onClick={() => {
                  if (player.current) {
                    player.current.currentTime = t.start;
                    player.current.scrollIntoView({ block: "center" });
                    void player.current.play();
                  }
                }}
              >
                <time>{stamp(t.start)}</time>
                <span>Голос {t.speaker}</span>
                <span>
                  <small>{t.separated && "Одновременно · "}{t.ru}</small>
                  <b lang="tt">{t.tt}</b>
                  {t.initial_ru && <small>До проверки · {t.initial_ru}</small>}
                  {t.warnings?.includes("possible_russian_word") && <em>В переводе могло остаться русское слово</em>}
                  {(t.conversion_attempts ?? 0) > 1 && <small>Повторный перенос тембра после проверки речи</small>}
                  {t.emotion && <small>{feelings[t.emotion]} · оценка по оригиналу</small>}
                  {(t.attempts ?? 0) > 1 && <small>Попыток синтеза · {t.attempts}</small>}
                  {t.speech_match !== undefined && t.speech_match < 0.78 && <em>Повторное распознавание расходится с текстом · {t.heard_tt || "слова не распознаны"}</em>}
                  {t.hold?.applied && (
                    <small>
                      Гласная «{t.hold.vowel}» удлинена на{" "}
                      {Math.round(t.hold.applied * 1000)} мс
                    </small>
                  )}
                  {t.conversion_fallback && <em>Сохранён прямой голос Anadil{t.conversion_fallback === "flat_pitch" ? " · после переноса потерялась интонация" : t.conversion_fallback === "diction" ? " · слова распознаются точнее" : ""}</em>}
                  {t.sync_error_ms !== undefined && Math.abs(t.sync_error_ms)>250 && <em>Конец фразы {t.sync_error_ms<0?"раньше":"позже"} на {Math.abs(t.sync_error_ms)} мс</em>}
                  {t.timing_warning && <em>Быстрая речь</em>}
                </span>
                <Play size={15} />
              </button>
            ))}
          </section>
        )}
        <footer>
          <HardDrive size={16} />
          Локальный прототип для частных исследований · Срок хранения задач до
          48 часов при работающем сервере
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);

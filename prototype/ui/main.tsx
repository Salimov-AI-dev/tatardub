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
type Line = {
  speaker?: number;
  start: number;
  ru: string;
  tt?: string;
  timing_warning?: boolean;
  hold?: { vowel: string; applied?: number };
};
type Progress = {
  meta: Meta;
  status: string;
  stage?: string;
  progress?: number;
  message?: string;
  voice_mode?: "classic" | "profile";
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
  recognize: "Распознаём русскую речь",
  speakers: "Различаем голоса",
  translate: "Переводим на татарский",
  audition: "Сравниваем голосовые пробы для каждой роли",
  speech: "Синтезируем речь",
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
  const [profile, setProfile] = useState(false);
  const [canCast, setCanCast] = useState(false);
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
        setCanCast(data.voice_modes?.includes("profile") ?? false);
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
          voice_mode: profile ? "profile" : "classic",
          consent: ok,
        }),
      });
      setJob(result);
    });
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
      localStorage.removeItem("clip");
      setClip(null);
      setJob(null);
      setName("");
      setOk(false);
      setOriginal(false);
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
                  <span>MP4, MKV, MOV, WebM или AVI · до 90 с и 400 МБ</span>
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
                <button className="quiet" disabled={busy} onClick={reset}>
                  <Trash2 size={16} />
                  {run
                    ? "Остановить и удалить"
                    : done
                      ? "Удалить и начать заново"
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
                {job.voice_mode === "profile" && (
                  <div className="casting">
                    <b>Голосовые пробы</b>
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
                {canCast && <label>
                  Подбор голоса
                  <select
                    value={profile ? "profile" : "classic"}
                    onChange={(e) => setProfile(e.target.value === "profile")}
                  >
                    <option value="classic">Обычный</option>
                    <option value="profile">С голосовыми пробами</option>
                  </select>
                </label>}
                {profile && (
                  <small>
                    Для каждой роли сравним два варианта с оригиналом и выберем
                    один на весь отрывок. Это займёт больше времени.
                  </small>
                )}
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
                  <small>{t.ru}</small>
                  <b lang="tt">{t.tt}</b>
                  {t.hold?.applied && (
                    <small>
                      Гласная «{t.hold.vowel}» удлинена на{" "}
                      {Math.round(t.hold.applied * 1000)} мс
                    </small>
                  )}
                  {t.timing_warning && <em>Сильное ускорение</em>}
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

import numpy as np
import polyphony as poly
from media_ops import capacity
from voices import RATE


class Encoder:
    def embed(self, w):
        return np.array([1.0, 0.0]) if np.mean(w) > 0 else np.array([0.0, 1.0])


def test_separate_two_or_three_and_ignore_flicker():
    mask = np.zeros((600, 8), bool)
    mask[0:100, 0] = True
    mask[50:150, 1] = True
    mask[200:400, 0:3] = True
    mask[450:460, 0:2] = True
    assert poly.regions(mask) == [(0, 150, [0, 1]), (200, 400, [0, 1, 2])]


def test_assignment_matches_voice_not_stem_order():
    stems = np.stack([-np.ones(16000), np.ones(16000)])
    mask = np.ones((100, 8), bool)
    mapping = poly.assignment(
        stems, [0, 6], mask, {0: np.array([1.0, 0.0]), 6: np.array([0.0, 1.0])}, Encoder()
    )
    assert mapping == [(0, 6), (1, 0)]


def test_solo_preferred_and_stems_private(monkeypatch):
    monkeypatch.setattr(poly, "SpeakerEncoder", Encoder)
    turns = [
        dict(speaker=1, start=0, end=1, _solo=(0, 1)),
        dict(speaker=1, separated=True, _audio=-np.ones(RATE)),
        dict(speaker=2, separated=True, _audio=-np.ones(RATE)),
    ]
    roles = poly.enroll(np.ones(RATE) * 0.1, turns)
    assert roles[1].indices == (0,) and roles[2].indices == (2,)
    assert all("_audio" not in t and "_solo" not in t for t in turns)


def test_parallel_timing_respects_next_same_role():
    turns = [
        dict(start=0, end=2, speaker=1, separated=True),
        dict(start=0.5, end=2, speaker=2, separated=True),
        dict(start=2, end=4, speaker=1),
    ]
    assert capacity(turns, 0, 4) == round(1.96 * RATE)
    assert capacity(turns, 1, 4) == round(1.46 * RATE)
    turns[1].pop("separated")
    assert capacity(turns, 0, 4) == round(0.46 * RATE)


def test_word_after_silence_follows_new_speaker():
    scores = np.zeros((300, 8))
    scores[:105, 0] = 1
    scores[158:, 1] = 1
    turns = [
        dict(
            start=1,
            end=2,
            ru="Это маяк",
            words=[dict(start=1, end=1.5, text="Это"), dict(start=1.6, end=2, text="маяк")],
        )
    ]
    out = poly.attribute(turns, scores, [0, 1])
    assert len(out) == 1 and out[0]["speaker"] == 2


def test_incomplete_overlap_preserves_original(monkeypatch):
    scores = np.zeros((300, 8))
    scores[:, 0] = 1
    scores[100:200, 1] = 1
    monkeypatch.setattr(poly, "activity", lambda x: scores)
    monkeypatch.setattr(poly, "role_encoder", Encoder)
    monkeypatch.setattr(poly, "checked", lambda index: None)
    monkeypatch.setattr(poly, "session", lambda path: None)
    monkeypatch.setattr(poly, "separated_lines", lambda *args: [dict(ru="фрагмент")])
    turns = [dict(start=1, end=2, ru="Всё здесь", words=[dict(start=1, end=2, text="Всё здесь")])]
    report = dict(speaker_request=0, detected_events=[])
    out = poly.analyze(None, np.ones(48000), turns, report, lambda *_: None)
    assert out[0]["ru"] == "Всё здесь"
    assert report["overlap_regions"][0]["status"] == "uncertain"
    report["detected_events"] = [(1, 2, "call")]
    poly.analyze(None, np.ones(48000), turns, report, lambda *_: None)
    assert not report["overlap_regions"]


def test_three_speakers_from_unrecognized_mix(monkeypatch):
    scores = np.zeros((300, 8))
    scores[50:250, [0, 3, 7]] = 1
    monkeypatch.setattr(poly, "activity", lambda x: scores)
    monkeypatch.setattr(poly, "role_encoder", Encoder)
    monkeypatch.setattr(poly, "checked", lambda index: index)
    monkeypatch.setattr(poly, "session", lambda path: path)

    def split(model, x, mask, people, offset, centers, encoder, net, review=False):
        assert net == 4 and people == [0, 3, 7]
        return [
            dict(speaker=k + 1, start=0.5, end=2.5, ru="Да!", separated=True, _audio=np.ones(RATE))
            for k in people
        ]

    monkeypatch.setattr(poly, "separated_lines", split)
    report = dict(speaker_request=0, detected_events=[])
    out = poly.analyze(None, np.ones(48000), [], report, lambda *_: None)
    assert [t["speaker"] for t in out] == [1, 2, 3]
    assert report["overlap_regions"][0]["status"] == "separated"
    assert all(capacity(out, i, 3) > RATE * 2 for i in range(3))


def test_keep_genuine_repetition_but_remove_duplicate_in_gap():
    mask = np.zeros((300, 8), bool)
    word = dict(start=0.2, end=0.5, text="Да")
    turns = [dict(start=0.2, end=0.5, words=[word], ru="Да")]
    lines = [dict(start=1, end=2, words=[dict(start=1, end=2, text="Да")], ru="Да")]
    assert poly.replace_interval(turns, 1, 2, lines, mask) == lines
    mask[20:50, 1] = True
    assert poly.replace_interval(turns, 1, 2, lines, mask) == turns + lines


def test_mixer_keeps_three_parallel_roles_and_stereo_bed(tmp_path, monkeypatch):
    import media_ops
    import soundfile as sf

    info = {"video": "h264", "duration": 1, "tracks": [{"language": "tat"}]}
    monkeypatch.setattr(media_ops, "invoke", lambda args, timeout: args[-1].touch())
    monkeypatch.setattr(media_ops, "inspect_clip", lambda path: info)
    times = np.arange(RATE) / RATE
    audio = [np.sin(2 * np.pi * hz * times) for hz in (300, 550, 750)]
    turns = [dict(speaker=k, start=0, end=1, tt="Әйе", separated=True) for k in (1, 2, 3)]
    bed = np.zeros((media_ops.MIX_RATE, 2), dtype="f")
    bed[:, 1] = 0.05 * np.sin(2 * np.pi * 125 * np.arange(len(bed)) / len(bed))
    media_ops.assemble(tmp_path, tmp_path / "in.mp4", info, turns, audio, bed)
    result, sr = sf.read(tmp_path / "dub.wav")
    assert sr == media_ops.MIX_RATE
    spectrum = abs(np.fft.rfft(result[:, 0])) / sr
    assert min(spectrum[[300, 550, 750]]) > 0.04
    np.testing.assert_allclose(result[:, 1] - result[:, 0], bed[:, 1], atol=4e-5)
    assert [t["audio_end"] for t in turns] == [1, 1, 1]


def test_acoustic_identity_can_split_and_rejoin_activity_channels():
    from role_match import reconcile

    turns = [dict(start=2 * i, end=2 * i + 2, speaker=slot) for i, slot in enumerate([1, 2, 2, 1])]
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    reconcile(turns, vectors, [0, 1, 2])
    assert [t["speaker"] for t in turns] == [1, 1, 2, 2]
    assert [t["activity_slot"] for t in turns] == [1, 2, 2, 1]
    assert "_anchor" not in turns[-1]


def test_simultaneous_stems_cannot_share_a_role_after_matching():
    from role_match import reconcile

    turns = [dict(start=2 * i, end=2 * i + 2, speaker=i + 1) for i in range(2)]
    turns.extend(dict(start=4, end=6, speaker=i + 1, separated=True, _region=400) for i in range(2))
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6], [1.0, 0.0]])
    reconcile(turns, vectors, [0, 1])
    assert [t["speaker"] for t in turns] == [1, 2, 2, 1]


def test_channel_change_does_not_detach_a_leading_word():
    scores = np.zeros((200, 8))
    scores[:70, 0] = 1
    scores[70:, 1] = 1
    words = [
        dict(start=0, end=0.7, text="Это"),
        dict(start=0.7, end=1.2, text="очень"),
        dict(start=1.2, end=2, text="просто."),
    ]
    turns = [dict(start=0, end=2, ru="Это очень просто.", words=words)]
    assert len(poly.attribute(turns, scores, [0, 1])) == 1


def test_overlay_short_noise_cannot_inject_an_impossible_caption(monkeypatch):
    from types import SimpleNamespace

    words = [SimpleNamespace(start=0, end=0.51, word="Неожиданно появился заголовок")]
    segment = SimpleNamespace(avg_logprob=-0.2, no_speech_prob=0.1, text=words[0].word, words=words)
    model = SimpleNamespace(transcribe=lambda *args, **kwargs: ([segment], None))
    monkeypatch.setattr(poly, "separate", lambda clip, count, net: np.ones((count, len(clip))))
    lines = poly.separated_lines(
        model, np.ones(9600), np.ones((60, 2), bool), [0, 1], 0, {}, Encoder(), None
    )
    assert not lines

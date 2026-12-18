from types import SimpleNamespace
import numpy as np
import pytest
import soundfile as sf
from voxtream_tts import render_lines
from voices import RATE
from server import Options


class Engine:
    ctx = SimpleNamespace(device="cpu")
    config = SimpleNamespace(mimi_sr=24000)

    def __init__(self):
        self.samples = []
        self.calls = []

    def encode_prompt(self, path):
        wave, rate = sf.read(path)
        assert rate == RATE and len(wave) >= rate
        self.samples.append(path)
        return path.stem

    def generate_stream(self, prompt_audio_path, prompt_encoding, text, language):
        assert prompt_audio_path.exists()
        self.calls.append((prompt_encoding, language))
        yield np.sin(np.arange(12000) * 0.05) * 0.1, 0


def test_reuses_prompts_and_preserves_simultaneous_roles(tmp_path):
    opts = Options(track=1, speakers=0, consent=True, voice_mode="voxtream")
    assert opts.voice_mode == "voxtream"
    roles = {i: SimpleNamespace(audio=np.full(RATE // 2, 0.1 * i)) for i in [1, 2]}
    lines = [
        dict(speaker=k, start=s, end=s + 1, tt="Әйе!", separated=True)
        for k, s in [(1, 0), (2, 0), (1, 2)]
    ]
    engine = Engine()
    result = render_lines(engine, roles, lines, 4, {}, lambda *args: None, tmp_path)
    assert len(result) == 3 and len(engine.samples) == 2
    assert engine.calls == [("role-1", "tt"), ("role-2", "tt"), ("role-1", "tt")]
    assert not list(tmp_path.iterdir())
    assert all(t["voice_model"] == "VoXtream3" for t in lines)


def test_empty_stream_fails_and_removes_reference(tmp_path):
    engine = Engine()
    engine.generate_stream = lambda **kw: iter(())
    with pytest.raises(ValueError, match="VoXtream3"):
        render_lines(
            engine,
            {1: SimpleNamespace(audio=np.ones(RATE))},
            [dict(speaker=1, tt="Сәлам")],
            3,
            {},
            lambda *args: None,
            tmp_path,
        )
    assert not list(tmp_path.iterdir())

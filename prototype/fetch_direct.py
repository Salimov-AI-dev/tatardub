"""Pin and verify the OmniVoice network, text vocabulary and Higgs codec for offline use."""

from pathlib import Path

from fetch import CACHE, download, verify

ROOT = CACHE / "omnivoice"
MODELS = {
    "gluschenko/omnivoice-onnx": (
        "4d4bb31790c2de902de0d19645fd13cf2d71a88b",
        {
            "onnx/omnivoice.quint8_per_channel.onnx": (
                4126395,
                "27ad2780a21db1ba914c1049b00b6bd88c73179548a97ec84877741d7b5f6263",
            ),
            "onnx/omnivoice.quint8_per_channel.onnx_data": (
                612773952,
                "38c0e1bb4a22f5cf10f541c16361c8bec2f1c2fc6233c313ca5e1e9d5dca90bf",
            ),
            "tokenizer.json": (
                11423986,
                "408f669b7e2b045fdf54201d815bd364e6667dbd845115da81239c40bc6dcfd1",
            ),
        },
    ),
    "onnx-community/OmniVoice-Onnx": (
        "a7be7c65cc118137683f49eff0f80fdf9d5b5dbf",
        {
            "audio_tokenizer/fp16/acoustic_encoder.onnx": (
                295846,
                "498f0fc6980a3f1fd175bf13bbf88e470d67c700c11268674d99780f9abdffda",
            ),
            "audio_tokenizer/fp16/acoustic_encoder.onnx.data": (
                102615040,
                "eab4ff631dbd1346c23656c5b0b1dcc40f4608edd7f7f508e0a044950e233116",
            ),
            "audio_tokenizer/fp16/higgs_decoder.onnx": (
                308494,
                "19b368e460fcf4a0352fd49127d37b75327b34a17e82c31599155f8968ce4002",
            ),
            "audio_tokenizer/fp16/higgs_decoder.onnx.data": (
                43100160,
                "5be7ff51d117dd1cd001b87ec6e6e93f61cbe923355c50841a15fcaf19f64a19",
            ),
            "audio_tokenizer/fp16/quantizer_encoder.onnx": (
                6091791,
                "e4ba2c2079127be1df367e11b03d3a4c1d53f37ec926e12409a36acbc6c6c1d5",
            ),
            "audio_tokenizer/semantic_encoder.onnx": (
                436736856,
                "db5751893fb44487658e8de1a88096b5421c590ac203c8d124b6972a990c79d3",
            ),
        },
    ),
}


def weights(*, acquire: bool = False) -> None:
    for repo, (revision, files) in MODELS.items():
        for name, (size, digest) in files.items():
            directory = ROOT / "fp32" if name == "audio_tokenizer/semantic_encoder.onnx" else ROOT
            path = directory / Path(name).name
            if acquire:
                download(
                    f"https://huggingface.co/{repo}/resolve/{revision}/{name}", path, size, digest
                )
            else:
                verify(path, size, digest)


if __name__ == "__main__":
    weights(acquire=True)

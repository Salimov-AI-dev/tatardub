"""Pinned 3D-Speaker model for local character identification."""

from fetch import CACHE, download, verify

NAME = "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx"
URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/" + NAME
PATH = CACHE / "speaker-models" / NAME
SIZE = 71441527
SHA256 = "eda0bf86422a9725a3523d5a1d3d75dedf340664e0ba65cfc1c7b2a78b6cf0b5"


def checked():
    verify(PATH, SIZE, SHA256)
    return PATH


if __name__ == "__main__":
    download(URL, PATH, SIZE, SHA256)
    print("Verified", checked().name)

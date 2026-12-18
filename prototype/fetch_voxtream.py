from fetch import CACHE, download, verify

ROOT = CACHE / "voxtream3"
REV = "85b52c66842b2b6547455be1c258a25d306b09b4"
FILES = {
    "model.safetensors": (
        945527960,
        "3f28537619b3356c561407e9871a8b28caf67b50ea0c147673c5604168d865bb",
    ),
    "config.json": (2181, "74283d6ba78703ea790d4656384347027ce6496b"),
    "phoneme_vocab.json": (2565, "d27ff640913397e469571e855050a342da4a7cdc"),
}
MIMI = "tokenizer-e351c8d8-checkpoint125.safetensors"
MREV = "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"
MINFO = (384644900, "09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50")


def fetch_mimi():
    download(
        f"https://huggingface.co/kyutai/moshiko-pytorch-bf16/resolve/{MREV}/{MIMI}",
        ROOT / MIMI,
        *MINFO,
    )


REDIM_REV = "c5bbe0b76e37df698c403f8844e41304ceab6307"
CODE = {
    "redimnet2/__init__.py": (1710, "12d2123cef7a4fbe5002330ce0d297e2932a2de5"),
    "redimnet2/layers/attention.py": (15397, "6c01f392d7d252c7cb311ea24fa653e999613ec3"),
    "redimnet2/layers/blocks.py": (12825, "b073ad3976574521ad0610be3d5e943bb28f58cf"),
    "redimnet2/layers/convnext.py": (4552, "bb46d1d40410945a75c54847b9c1fdc8c9e68456"),
    "redimnet2/layers/features.py": (5503, "b413f296d0d17f1a5505dccc7a2e40d9acb93971"),
    "redimnet2/layers/features_tf.py": (17553, "1cdae7239d6a5cc1af3bc61810b0ffad36f9094e"),
    "redimnet2/layers/layernorm.py": (2833, "404ff787fefd291f2212fa5c5bc22e019c252c03"),
    "redimnet2/layers/poolings.py": (11893, "a0d0b8d4c3d803b76b526ff3911d4be204202880"),
    "redimnet2/layers/redim_structural.py": (3306, "9da65364496c13152fe086bdef9fa91da7ac6e43"),
    "redimnet2/layers/resblocks.py": (3965, "990286b7c0f9108d64630f597a6eff969f43c418"),
    "redimnet2/redimnet2.py": (18673, "baa62efd6bdc3b61615b8bdef85af44eecf99f94"),
}
REDIM = "b3-vb2+vox2+cnc2_v0-lm.pt"
RINFO = (19255908, "b64989536ef8822447d72517ad9019b870a951e85a3f176f0ed42d2a4c3d811d")
ALL = {**FILES, **CODE, MIMI: MINFO, REDIM: RINFO}


def fetch_redim():
    for f, (size, h) in CODE.items():
        download(
            f"https://raw.githubusercontent.com/PalabraAI/redimnet2/{REDIM_REV}/{f}",
            ROOT / f,
            size,
            h,
        )
    download(
        "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/"
        + REDIM.replace("+", "%2B"),
        ROOT / REDIM,
        *RINFO,
    )


def ready() -> bool:
    runtime = ROOT.parent / "vt-runtime"
    required = (
        "voxtream/generator.py",
        "torchtune",
        "moshi",
        "espeakng_loader",
        "torchaudio",
        "silero_vad",
        ".tt-ready",
    )
    return all((runtime / f).exists() for f in required) and all(
        (ROOT / f).is_file() and (ROOT / f).stat().st_size == size for f, (size, _) in ALL.items()
    )


def check():
    for f, (size, h) in ALL.items():
        verify(ROOT / f, size, h)


if __name__ == "__main__":
    fetch_redim()
    fetch_mimi()
    for f, (size, h) in FILES.items():
        download(f"https://huggingface.co/herimor/voxtream3/resolve/{REV}/{f}", ROOT / f, size, h)
    check()

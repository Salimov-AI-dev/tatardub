"""Evaluation only: speaker verification independent of the two voice converters."""

from fetch import CACHE, download, verify

MODEL = "microsoft/wavlm-base-plus-sv"
ROOT = CACHE / "wavlm-base-plus-sv"
REVISION = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
FILES = {
    "config.json": (58639, "1b6ea0f4e7116bf5ff45c29c05d161dbc083b2c8"),
    "preprocessor_config.json": (215, "10f6def8c83d70a2b087a567dcf523b75152a80b"),
    "pytorch_model.bin": (
        404547053,
        "e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad",
    ),
}


def verify_verifier() -> None:
    for name, (size, digest) in FILES.items():
        verify(ROOT / name, size, digest)


if __name__ == "__main__":
    for name, (size, digest) in FILES.items():
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        download(url, ROOT / name, size, digest)
        print("Verified", name, flush=True)

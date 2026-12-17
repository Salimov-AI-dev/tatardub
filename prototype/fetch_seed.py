"""Optional local voice study. Only data files, no downloaded Python code."""

from fetch import CACHE, download, verify

MODEL = "moonbox-dev/Seed-VC-v2-ONNX"
REVISION = "dc7f5b75ad555dfa5a9428e62f995bbef926aa08"
ROOT = CACHE / "seed-vc-v2" / "fp16"
FILES = {
    "campplus.onnx": (14699146, "efb8605c69a2053b17a8c811b980f381565f9577604f7df29bdf4c9a8b0c9359"),
    "regulator.onnx": (8411209, "5f433f2e28e5b1482715b5d14dbc76df799e30672581feca73bf9863edbd5cbf"),
    "mel_basis.npy": (164288, "25597c053ff4b281f7ba2fa913adb777b4d092948647ef177eb9c93d34000360"),
    "estimator.onnx": (
        135543998,
        "ba218be8d52a153313240587bebf57c72cef060cc3592675cadf7c26fbddc0d8",
    ),
    "vocoder.onnx": (226714260, "aad87ed5b37bef6879d976df175cfd5985774713a8dea4c1c14ebc78fde36f6a"),
    "content.onnx": (519311810, "3d97f097f695161888b0c94f3b6a5d73f14a022912a9d5099131585572eefead"),
}


def verify_seed() -> None:
    for name, (size, digest) in FILES.items():
        verify(ROOT / name, size, digest)


if __name__ == "__main__":
    for name, (size, digest) in FILES.items():
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/fp16/{name}"
        download(url, ROOT / name, size, digest)
        print("Verified", name, flush=True)

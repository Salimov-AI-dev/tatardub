"""Pinned local MoE translator. Resume only completed blocks."""

from fetch_trial import download, local_path

ASSET = dict(
    repo="mradermacher/Hy-MT3-30B-A3B-GGUF",
    rev="01dfa055f10112bb5cdaafb07ef9e22d041d0566",
    file="Hy-MT3-30B-A3B.Q3_K_M.gguf",
    size=14446330880,
    digest="6cb2da27c8bec2977501cf276940cf9bafcd40909d60be3fa78ec4800cc3b29c",
)
MODEL = local_path(ASSET)


def installed():
    return MODEL.is_file() and MODEL.stat().st_size == ASSET["size"]


if __name__ == "__main__":
    download(ASSET)

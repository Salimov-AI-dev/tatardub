"""Check CUDA replay against eager Anadil with identical reference and random seeds."""

from time import perf_counter
import numpy as np

from dub_gpu import enable_cuda
from benchmarks.decoder import replay_decoder


def main():
    if not enable_cuda():
        raise RuntimeError("The decoder probe needs CUDA")
    from anadil_trial import Anadil
    from quality_set import PUBLIC, initialize

    data, refs = initialize(PUBLIC)
    engine = Anadil(gpu=True)
    engine.steps = 16
    prompts = {k: engine.reference(x) for k, x in refs.items()}
    status = {}
    for i in [3, 0, 1]:
        turn = data["trials"][i]
        args = turn["tt"], prompts[turn["speaker"]], 1729 + 10 * i
        start = perf_counter()
        expected = engine.speak(*args)
        eager = perf_counter() - start
        start = perf_counter()
        with replay_decoder(engine, status):
            actual = engine.speak(*args)
        print(turn["id"], eager, perf_counter() - start, status, flush=True)
        np.testing.assert_array_equal(expected, actual)
        if "decoder_fallback" in status:
            raise RuntimeError("CUDA replay unavailable")


if __name__ == "__main__":
    main()

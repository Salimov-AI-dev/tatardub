"""Replay only VoxCPM2's deterministic denoising step with fresh inputs.

Random noise, reference preparation, autoregressive stopping and decoding
stay in the original runtime. Cache lifetime must end before offloading.
"""

from contextlib import contextmanager


class Solver:
    def __init__(self, torch, solve, status):
        self.torch = torch
        self.solve = solve
        self.status = status
        self.graph = None
        self.failed = False

    def capture(self, args):
        torch = self.torch
        cuda = torch.cuda
        self.fixed = {k: v.clone() if torch.is_tensor(v) else v for k, v in args.items()}
        stream = cuda.Stream()
        stream.wait_stream(cuda.current_stream())
        with cuda.stream(stream):
            for _ in range(3):
                self.solve(**self.fixed)
        cuda.current_stream().wait_stream(stream)
        graph = cuda.CUDAGraph()
        with cuda.graph(graph, stream=stream):
            self.result = self.solve(**self.fixed)
        graph.replay()
        if not torch.equal(self.result, self.solve(**args)):
            raise ValueError("Non-identical CUDA graph replay")
        self.graph = graph

    def __call__(self, **args):
        if self.failed:
            return self.solve(**args)
        try:
            if self.graph is None:
                self.capture(args)
            for k, v in args.items():
                target = self.fixed[k]
                if self.torch.is_tensor(v):
                    if (target.shape, target.dtype, target.device) != (v.shape, v.dtype, v.device):
                        return self.solve(**args)
                    target.copy_(v)
                elif target != v:
                    return self.solve(**args)
            self.graph.replay()
            self.status["decoder_replays"] = self.status.get("decoder_replays", 0) + 1
            return self.result.clone()
        except (ValueError, RuntimeError) as exc:
            self.status["decoder_fallback"] = type(exc).__name__
            self.failed = True
            self.graph = None
            self.fixed = {}
            self.result = None
        return self.solve(**args)


@contextmanager
def replay_decoder(model, report):
    decoder = model.model.feat_decoder
    solver = Solver(model.torch, decoder.solve_euler, report)
    decoder.solve_euler = solver
    try:
        yield
    finally:
        del decoder.solve_euler

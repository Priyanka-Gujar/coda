"""Benchmark Whisper ASR engines on the Brazilian Portuguese COD clips.

Three backends are supported, openai-whisper, faster-whisper and mlx-whisper.
Scoring, reporting and dataset loading are shared, see run_benchmark and
languages.pt_br. Run with no args for all engines, or pass engine names.
"""
import os

from engines import make_faster_whisper, make_mlx_whisper, make_whisper
from run_benchmark import main_for

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

SIZES = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]
# The sizes the whisper-livekit backend streams pt with on mlx-whisper, so the
# streaming benchmark has a full-file result from the same weights
MLX_SIZES = ["small", "large-v3", "large-v3-turbo"]


def build_engines(args):
    engines = {}
    for size in SIZES:
        engines[f"whisper-{size}"] = \
            lambda size=size: make_whisper(size, args.language, args.device)
        engines[f"faster-whisper-{size}"] = \
            lambda size=size: make_faster_whisper(size, args.language,
                                                  args.fw_device, args.compute_type)
    for size in MLX_SIZES:
        engines[f"mlx-whisper-{size}"] = \
            lambda size=size: make_mlx_whisper(size, args.language)
    return engines


def main():
    return main_for("pt_br", build_engines)


if __name__ == "__main__":
    main()

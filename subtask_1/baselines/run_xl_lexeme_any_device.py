"""Run the organisers' XL-LEXEME baseline on machines without an NVIDIA GPU.

run_xl_lexeme_baseline.py hardcodes device="cuda". This launcher leaves that
script unmodified and replaces only the device: CUDA if available, then Apple
GPU (MPS), then CPU. It accepts the same arguments as the baseline.
"""

import runpy
from pathlib import Path

import torch
import WordTransformer as word_transformer_module

BASELINE = Path(__file__).resolve().parents[2] / "competition" / "baselines" / "subtask_1" / "run_xl_lexeme_baseline.py"

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


class AnyDeviceWordTransformer(word_transformer_module.WordTransformer):
    def __init__(self, *args, **kwargs):
        kwargs["device"] = DEVICE
        super().__init__(*args, **kwargs)


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    word_transformer_module.WordTransformer = AnyDeviceWordTransformer
    runpy.run_path(str(BASELINE), run_name="__main__")

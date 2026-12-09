"""Keep numerical and rendering smoke checks small, isolated, and self-contained inside toy_experiments."""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def single_threaded_cpu(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(plt, "show", lambda: None)
    yield
    torch.set_num_threads(threads)

"""Keep numerical and rendering smoke checks small and isolated."""

import matplotlib
import matplotlib.pyplot as plt
import pytest
import torch

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def single_threaded_cpu(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(plt, "show", lambda: None)
    yield
    torch.set_num_threads(threads)

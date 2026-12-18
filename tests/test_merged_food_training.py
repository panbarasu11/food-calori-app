from __future__ import annotations

import torch.nn as nn
import pytest

from src.train_merged_food_classifier import _metrics, _set_fine_tuning_layers


class _FakeVisionModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])
        self.post_layernorm = nn.LayerNorm(4)


class _FakeClipModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = _FakeVisionModel()
        self.visual_projection = nn.Linear(4, 4)
        self.text_model = nn.Linear(4, 4)


def test_finetuning_unfreezes_only_the_requested_vision_layers_and_projection() -> None:
    model = _FakeClipModel()

    selected = _set_fine_tuning_layers(model, fine_tune_layers=1)

    assert selected == [model.vision_model.encoder.layers[-1]]
    assert not any(parameter.requires_grad for parameter in model.vision_model.encoder.layers[0].parameters())
    assert all(parameter.requires_grad for parameter in model.vision_model.encoder.layers[-1].parameters())
    assert all(parameter.requires_grad for parameter in model.visual_projection.parameters())
    assert not any(parameter.requires_grad for parameter in model.text_model.parameters())


def test_classifier_metrics_include_macro_and_per_class_scores() -> None:
    import numpy as np

    metrics = _metrics(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0, 1, 1, 1]),
        ["idli", "samosa"],
    )

    assert metrics["top1_accuracy"] == 0.75
    assert metrics["macro_precision"] == pytest.approx(5 / 6)
    assert metrics["macro_recall"] == 0.75
    assert metrics["macro_f1"] == pytest.approx(11 / 15)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]

from __future__ import annotations

import json

import pytest
import tensorflow as tf

from src.train_classifier import _make_backbone_config_json_safe


def test_backbone_rescaling_tensors_are_json_serializable() -> None:
    scale = tf.constant([2.0, 2.1, 2.2])
    layer = tf.keras.layers.Rescaling(scale=scale, offset=0.0)
    backbone = tf.keras.Sequential([tf.keras.Input((4, 4, 3)), layer])

    _make_backbone_config_json_safe(backbone)

    config = json.loads(json.dumps(layer.get_config()))
    assert config["scale"] == pytest.approx([2.0, 2.1, 2.2])

"""Food image classification inference (top-k predictions + feature extraction)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.labels import canonicalize_label
from src.nutrition import format_display_name


class FoodClassifier:
    """Uses local CLIP zero-shot labels and EfficientNet features for portion estimation."""

    INPUT_SIZE = (224, 224)
    CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

    def __init__(
        self,
        model_path: Path,
        class_names_path: Path,
        candidate_names: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.model = None
        self.feature_extractor = None
        self.class_names: list[str] = []
        self.candidate_names = list(candidate_names or [])
        self._clip_model = None
        self._clip_processor = None
        self._clip_text_features = None
        self._clip_device = None
        self._food_head = None
        self._food_head_class_names: list[str] = []
        self._load()

    @staticmethod
    def _keras_api_for_model(model_path: Path) -> Any:
        with model_path.open("rb") as model_file:
            signature = model_file.read(8)
        if signature == b"\x89HDF\r\n\x1a\n":
            import tf_keras

            return tf_keras
        from tensorflow import keras

        return keras

    def _load(self) -> None:
        if self.class_names_path.exists():
            with self.class_names_path.open("r", encoding="utf-8") as f:
                self.class_names = list(json.load(f))

        if not self.model_path.exists():
            return

        keras_api = self._keras_api_for_model(self.model_path)
        self.model = keras_api.models.load_model(self.model_path)
        try:
            avg_pool = self.model.get_layer("avg_pool").output
            self.feature_extractor = keras_api.Model(
                inputs=self.model.input,
                outputs=[self.model.output, avg_pool],
            )
        except ValueError:
            self.feature_extractor = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None and len(self.class_names) > 0

    @property
    def open_vocab_ready(self) -> bool:
        return self._clip_model is not None and self._clip_text_features is not None

    @property
    def trained_food_head_ready(self) -> bool:
        return self._food_head is not None

    def _prepare_image(self, image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB").resize(self.INPUT_SIZE, Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    @staticmethod
    def _clip_encoder_source(model_dir: Path, model_id: str) -> str:
        local_encoder = Path(model_dir) / "clip_food_encoder"
        return str(local_encoder) if local_encoder.is_dir() else model_id

    @staticmethod
    def _prediction_candidates(
        candidate_names: list[str],
        class_names: list[str],
        food_head_class_names: list[str],
    ) -> list[str]:
        return list(
            dict.fromkeys(
                canonicalize_label(name)
                for name in [*candidate_names, *class_names, *food_head_class_names]
            )
        )

    def _load_open_vocab(self) -> None:
        if self.open_vocab_ready:
            return

        import torch
        from transformers import CLIPModel, CLIPProcessor

        if self._clip_model is None:
            self._clip_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._clip_processor = CLIPProcessor.from_pretrained(self.CLIP_MODEL_ID)
            source = self._clip_encoder_source(self.model_path.parent, self.CLIP_MODEL_ID)
            self._clip_model = CLIPModel.from_pretrained(source).to(self._clip_device)
            self._clip_model.eval()

        self._load_trained_food_head()
        names = self._prediction_candidates(
            self.candidate_names,
            self.class_names,
            self._food_head_class_names,
        )
        prompts = [f"a photo of {format_display_name(name).lower()} food" for name in names]
        text_features = []
        with torch.inference_mode():
            for start in range(0, len(prompts), 64):
                inputs = self._clip_processor(
                    text=prompts[start : start + 64],
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(self._clip_device)
                outputs = self._clip_model.text_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
                features = self._clip_model.text_projection(outputs.pooler_output)
                text_features.append(features)

        self._clip_text_features = torch.cat(text_features, dim=0)
        self._clip_text_features = torch.nn.functional.normalize(self._clip_text_features, dim=-1)
        self.candidate_names = names

    def _predict_open_vocab(
        self,
        image: Image.Image,
        top_k: int,
    ) -> list[dict[str, Any]]:
        import torch

        self._load_open_vocab()
        self._load_trained_food_head()
        inputs = self._clip_processor(images=image.convert("RGB"), return_tensors="pt").to(self._clip_device)
        with torch.inference_mode():
            outputs = self._clip_model.vision_model(pixel_values=inputs["pixel_values"])
            image_features = self._clip_model.visual_projection(outputs.pooler_output)
            image_features = torch.nn.functional.normalize(image_features, dim=-1)
            logits = image_features @ self._clip_text_features.T
            logits = logits * self._clip_model.logit_scale.exp()
            probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()

            food_head_probs = None
            if self._food_head is not None:
                food_head_probs = torch.softmax(self._food_head(image_features), dim=-1)[0].cpu().numpy()

        probabilities, prediction_source = self._combine_probabilities(
            probabilities,
            food_head_probs,
            self.candidate_names,
            self._food_head_class_names,
        )

        top_indices = np.argsort(probabilities)[::-1][: min(top_k, len(self.candidate_names))]
        return [
            {
                "food": self.candidate_names[idx],
                "display_name": format_display_name(self.candidate_names[idx]),
                "confidence": round(float(probabilities[idx]), 4),
                "prediction_source": prediction_source,
            }
            for idx in top_indices
        ]

    def _load_trained_food_head(self) -> None:
        if self._food_head is not None:
            return
        checkpoint_path = self.model_path.parent / "clip_food_classifier.pt"
        if not checkpoint_path.exists():
            return

        import torch
        import torch.nn as nn

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("model_id") != self.CLIP_MODEL_ID:
            raise RuntimeError(
                f"Food-head checkpoint uses a different image encoder: {checkpoint.get('model_id')}."
            )
        class_names = checkpoint.get("class_names")
        embedding_dim = int(checkpoint.get("embedding_dim", 0))
        if not isinstance(class_names, list) or not class_names or embedding_dim <= 0:
            raise RuntimeError(f"Food-head checkpoint is invalid: {checkpoint_path}")
        head = nn.Linear(embedding_dim, len(class_names))
        head.load_state_dict(checkpoint["state_dict"])
        self._food_head = head.to(self._clip_device)
        self._food_head.eval()
        self._food_head_class_names = class_names

    @staticmethod
    def _combine_probabilities(
        clip_probs: np.ndarray,
        supervised_probs: np.ndarray | None,
        candidate_names: list[str],
        supervised_class_names: list[str],
    ) -> tuple[np.ndarray, str]:
        """Blend the trained food head with CLIP while retaining open-vocabulary candidates."""
        if supervised_probs is None:
            return clip_probs, "clip"
        if len(supervised_probs) != len(supervised_class_names):
            raise RuntimeError("Trained food-head output does not match its saved class list.")

        candidate_indices = {
            canonicalize_label(name): idx for idx, name in enumerate(candidate_names)
        }
        normalized_head_names = [canonicalize_label(name) for name in supervised_class_names]
        missing_labels = [
            name for name in normalized_head_names if name not in candidate_indices
        ]
        if missing_labels:
            raise RuntimeError(
                f"Trained food-head labels are missing from the food candidates: {missing_labels}"
            )
        aligned_probs = np.zeros_like(clip_probs)
        for class_idx, name in enumerate(normalized_head_names):
            aligned_probs[candidate_indices[name]] += float(supervised_probs[class_idx])
        combined = 0.5 * clip_probs + 0.5 * aligned_probs
        combined /= combined.sum()
        return combined, "clip+trained_head"

    def predict_topk(self, image: Image.Image, k: int = 3) -> tuple[list[dict[str, Any]], np.ndarray | None]:
        """
        Return zero-shot food predictions and optional EfficientNet embedding.
        """
        if not self.is_ready:
            raise RuntimeError(
                f"Classifier model not loaded (expected {self.model_path} and {self.class_names_path})."
            )

        batch = self._prepare_image(image)
        features = None
        if self.feature_extractor is not None:
            _, feat_arr = self.feature_extractor.predict(batch, verbose=0)
            features = feat_arr[0].astype(np.float32)
        else:
            self.model.predict(batch, verbose=0)

        results = self._predict_open_vocab(image, top_k=k)
        return results, features

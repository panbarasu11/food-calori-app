"""Flask REST API and web server for Food Recognition and Calorie Estimation."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from src.config import AppConfig
from src.db import add_log, delete_log, get_history, get_summary, init_db
from src.portion import InferencePipeline


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _read_uploaded_image(req) -> Image.Image:
    """Validate and decode an uploaded image from multipart form-data (`image` or `file`)."""
    file_obj = req.files.get("image") or req.files.get("file")
    if file_obj is None or not file_obj.filename:
        raise ValueError("No image file provided under form field 'image'.")

    ext = Path(file_obj.filename).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    raw_bytes = file_obj.read()
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc
    return img


def _read_manual_selection(
    req,
) -> list[list[tuple[float, float]]] | None:
    raw_selection = req.form.get("selection")
    if raw_selection is None:
        return None

    try:
        selection_data = json.loads(raw_selection)
    except json.JSONDecodeError as exc:
        raise ValueError("Manual selection must be valid JSON.") from exc

    if not isinstance(selection_data, list) or not selection_data:
        raise ValueError("Manual selection must contain at least one outlined food item.")
    if (
        isinstance(selection_data[0], list)
        and len(selection_data[0]) == 2
        and all(not isinstance(value, (list, dict)) for value in selection_data[0])
    ):
        selections = [selection_data]
    else:
        selections = selection_data

    polygons: list[list[tuple[float, float]]] = []
    for points in selections:
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError("Each manual food outline must contain at least 3 points.")
        polygon: list[tuple[float, float]] = []
        for point in points:
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("Each manual selection point must contain x and y coordinates.")
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError) as exc:
                raise ValueError("Manual selection coordinates must be numbers.") from exc
            if not math.isfinite(x) or not math.isfinite(y) or not 0 <= x <= 1 or not 0 <= y <= 1:
                raise ValueError("Manual selection coordinates must be finite values between 0 and 1.")
            polygon.append((x, y))

        doubled_area = sum(
            polygon[idx][0] * polygon[(idx + 1) % len(polygon)][1]
            - polygon[(idx + 1) % len(polygon)][0] * polygon[idx][1]
            for idx in range(len(polygon))
        )
        if abs(doubled_area) < 1e-6:
            raise ValueError("Manual selection must outline an area.")
        polygons.append(polygon)
    return polygons


def create_app(
    config: AppConfig | None = None,
    pipeline: InferencePipeline | None = None,
) -> Flask:
    """Create and configure the Flask application, loading models once at startup."""
    load_dotenv()
    cfg = config or AppConfig.from_env()
    init_db(cfg.db_path)

    app = Flask(
        __name__,
        template_folder=str(cfg.base_dir / "templates"),
        static_folder=str(cfg.base_dir / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_bytes
    app.config["APP_CONFIG"] = cfg

    # Load ML pipeline once at startup
    service = pipeline or InferencePipeline(cfg)
    app.config["PIPELINE"] = service

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_err: RequestEntityTooLarge):
        return (
            jsonify({"error": f"File too large. Maximum allowed size is {cfg.max_upload_mb} MB."}),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(_err: Any):
        return jsonify({"error": "Endpoint not found."}), 404

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html", confidence_threshold=cfg.confidence_threshold)

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "classifier_ready": service.classifier.is_ready,
                "open_vocab_loaded": service.classifier.open_vocab_ready,
                "trained_food_head_ready": getattr(
                    service.classifier, "trained_food_head_ready", False
                ),
                "portion_head_ready": service.portion_mlp.is_ready,
                "num_nutrition_classes": len(service.catalog.nutrition_map),
                "segmentation_backend": cfg.segmentation_backend,
                "depth_backend": cfg.depth_backend,
            }
        )

    @app.route("/api/classes", methods=["GET"])
    def get_classes():
        classes = service.catalog.list_classes()
        for item in classes:
            density = service.catalog.get_density(item["class_name"])
            item["density_g_per_cm3"] = density.density_g_per_cm3
            item["density_profile"] = density.class_name
            item["density_source"] = density.source
        return jsonify({"classes": classes})

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        try:
            image = _read_uploaded_image(request)
            result = service.predict_food(image, top_k=3)
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            return jsonify({"error": f"Prediction failed: {exc}"}), 500

    @app.route("/api/estimate_portion", methods=["POST"])
    def api_estimate_portion():
        try:
            image = _read_uploaded_image(request)
            selection_polygons = _read_manual_selection(request)
            result = service.estimate_portion(image, selection_polygons=selection_polygons)
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            return jsonify({"error": f"Portion estimation failed: {exc}"}), 500

    @app.route("/api/calculate", methods=["POST"])
    def api_calculate():
        data = request.get_json(silent=True) or {}
        food = data.get("food")
        grams = data.get("grams")
        if not food or grams is None:
            return jsonify({"error": "JSON body must include 'food' and 'grams'."}), 400
        try:
            grams_val = float(grams)
            grams_low = float(data["grams_low"]) if data.get("grams_low") is not None else None
            grams_high = float(data["grams_high"]) if data.get("grams_high") is not None else None
            conf = float(data["confidence"]) if data.get("confidence") is not None else None
            if conf is not None and not math.isfinite(conf):
                raise ValueError("confidence must be a finite number.")
            result = service.catalog.calculate(
                food_name=str(food),
                grams=grams_val,
                grams_low=grams_low,
                grams_high=grams_high,
                confidence=conf,
            )
            return jsonify(result)
        except (ValueError, KeyError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/log", methods=["POST"])
    def api_log():
        data = request.get_json(silent=True) or {}
        food = data.get("food")
        grams = data.get("grams")
        if not food or grams is None:
            return jsonify({"error": "JSON body must include 'food' and 'grams'."}), 400

        try:
            grams_val = float(grams)
            if not math.isfinite(grams_val) or grams_val <= 0:
                return jsonify({"error": "grams must be a finite positive number."}), 400

            grams_low = float(data["grams_low"]) if data.get("grams_low") is not None else None
            grams_high = float(data["grams_high"]) if data.get("grams_high") is not None else None
            conf = float(data["confidence"]) if data.get("confidence") is not None else None
            calculated = service.catalog.calculate(
                food_name=str(food),
                grams=grams_val,
                grams_low=grams_low,
                grams_high=grams_high,
                confidence=conf,
            )
            grams_val = float(calculated["grams"])
            grams_low, grams_high = calculated["ranges"]["grams"]

            cal_raw = data.get("calibrated", False)
            if isinstance(cal_raw, str):
                calibrated = cal_raw.strip().lower() in {"1", "true", "yes"}
            else:
                calibrated = bool(cal_raw)

            saved = add_log(
                db_path=cfg.db_path,
                food_name=str(food),
                grams=grams_val,
                grams_low=grams_low,
                grams_high=grams_high,
                kcal=float(calculated["kcal"]),
                carbs_g=float(calculated["carbs_g"]),
                protein_g=float(calculated["protein_g"]),
                fat_g=float(calculated["fat_g"]),
                confidence=conf,
                calibrated=calibrated,
                measurement_source=data.get("measurement_source", "estimated"),
                notes=str(data.get("notes", "")),
                timestamp=data.get("timestamp"),
            )
            return jsonify({"entry": saved}), 201
        except (ValueError, KeyError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/history", methods=["GET"])
    def api_history():
        date_str = request.args.get("date")
        try:
            entries = get_history(cfg.db_path, date_str=date_str)
            return jsonify({"date": date_str, "entries": entries})
        except ValueError as exc:
            return jsonify({"error": f"Invalid date format (expected YYYY-MM-DD): {exc}"}), 400

    @app.route("/api/summary", methods=["GET"])
    def api_summary():
        date_str = request.args.get("date")
        try:
            summary = get_summary(cfg.db_path, date_str=date_str, days=7)
            return jsonify(summary)
        except ValueError as exc:
            return jsonify({"error": f"Invalid date format (expected YYYY-MM-DD): {exc}"}), 400

    @app.route("/api/log/<int:log_id>", methods=["DELETE"])
    def api_delete_log(log_id: int):
        deleted = delete_log(cfg.db_path, log_id)
        if not deleted:
            return jsonify({"error": f"Log entry {log_id} not found."}), 404
        return jsonify({"deleted": True, "id": log_id})

    return app


if __name__ == "__main__":
    cfg = AppConfig.from_env()
    application = create_app(cfg)
    application.run(host=cfg.host, port=cfg.port, debug=False)

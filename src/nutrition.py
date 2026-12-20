"""Nutrition and food density lookup and calorie/macro calculation utilities."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NutritionPer100g:
    class_name: str
    kcal: float
    carbs_g: float
    protein_g: float
    fat_g: float


@dataclass(frozen=True)
class DensityInfo:
    class_name: str
    density_g_per_cm3: float
    source: str
    notes: str


def normalize_food_name(name: str) -> str:
    """Normalize user or model food label into canonical snake_case class key."""
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def format_display_name(class_name: str) -> str:
    """Convert snake_case class name to human-friendly title."""
    return class_name.replace("_", " ").title()


class NutritionCatalog:
    """Loads per-100g nutrition and density CSV tables and computes portion nutrition."""

    NEAREST_NUTRITION_CLASS = {
        "aloo_gobi": "samosa",
        "aloo_masala": "samosa",
        "bhindi_masala": "chicken_curry",
        "biryani": "paella",
        "burger": "hamburger",
        "butter_naan": "garlic_bread",
        "chai": "hot_and_sour_soup",
        "chapati": "pancakes",
        "chole": "hummus",
        "chole_bhature": "falafel",
        "coconut_chutney": "guacamole",
        "dhokla": "bread_pudding",
        "dum_aloo": "chicken_curry",
        "fish_curry": "chicken_curry",
        "ghevar": "baklava",
        "gulab_jamun": "donuts",
        "green_chutney": "guacamole",
        "idli": "pancakes",
        "jalebi": "churros",
        "kaathi_rolls": "breakfast_burrito",
        "kadai_paneer": "chicken_curry",
        "kebab": "steak",
        "kheer": "bread_pudding",
        "kulfi": "ice_cream",
        "lassi": "frozen_yogurt",
        "momos": "dumplings",
        "modak": "dumplings",
        "mutton_curry": "chicken_curry",
        "paani_puri": "samosa",
        "pakode": "onion_rings",
        "palak_paneer": "chicken_curry",
        "pav_bhaji": "hummus",
        "poha": "fried_rice",
        "rajma_curry": "hummus",
        "ras_malai": "cheesecake",
        "shahi_paneer": "chicken_curry",
        "white_rice": "fried_rice",
    }
    NEAREST_DENSITY_CLASS = {
        **NEAREST_NUTRITION_CLASS,
        "dabeli": "hamburger",
        "dal": "hummus",
        "dal_makhani": "hummus",
        "dosa": "pancakes",
        "kofta": "falafel",
        "masala_dosa": "pancakes",
        "naan": "garlic_bread",
        "paneer": "cheese_plate",
        "vadapav": "hamburger",
    }
    NUTRITION_SOURCES = {
        "dal_makhani": "Indian Nutrient Databank (INDB), recipe OSR139",
        "masala_dosa": "Indian Nutrient Databank (INDB), recipe ASC146",
    }

    def __init__(self, nutrition_csv: Path, density_csv: Path) -> None:
        self.nutrition_csv = Path(nutrition_csv)
        self.density_csv = Path(density_csv)
        self.nutrition_map: dict[str, NutritionPer100g] = self._load_nutrition()
        self.density_map: dict[str, DensityInfo] = self._load_density()
        missing_density = {
            food
            for food in self.nutrition_map
            if food not in self.density_map
            and self.NEAREST_DENSITY_CLASS.get(food, food) not in self.density_map
        }
        if missing_density:
            raise ValueError(
                f"Missing density profiles for nutrition classes: {sorted(missing_density)}"
            )
        missing_aliases = {
            profile
            for profile in self.NEAREST_NUTRITION_CLASS.values()
            if profile not in self.nutrition_map or profile not in self.density_map
        }
        missing_density_aliases = {
            profile
            for profile in self.NEAREST_DENSITY_CLASS.values()
            if profile not in self.density_map
        }
        if missing_aliases:
            raise ValueError(
                f"Nearest-food aliases reference missing nutrition profiles: {sorted(missing_aliases)}"
            )
        if missing_density_aliases:
            raise ValueError(
                f"Nearest-food aliases reference missing density profiles: "
                f"{sorted(missing_density_aliases)}"
            )

    def _load_nutrition(self) -> dict[str, NutritionPer100g]:
        if not self.nutrition_csv.exists():
            raise FileNotFoundError(f"Nutrition CSV not found: {self.nutrition_csv}")
        records: dict[str, NutritionPer100g] = {}
        with self.nutrition_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row_number, row in enumerate(reader, start=2):
                key = normalize_food_name(row["class_name"])
                try:
                    values = {
                        field: float(row[field])
                        for field in ("kcal", "carbs_g", "protein_g", "fat_g")
                    }
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid nutrition data for '{key}' at row {row_number}.") from exc
                if any(not math.isfinite(value) or value < 0 for value in values.values()):
                    raise ValueError(f"Invalid nutrition values for '{key}' at row {row_number}.")
                records[key] = NutritionPer100g(
                    class_name=key,
                    **values,
                )
        return records

    def _load_density(self) -> dict[str, DensityInfo]:
        if not self.density_csv.exists():
            raise FileNotFoundError(f"Density CSV not found: {self.density_csv}")
        records: dict[str, DensityInfo] = {}
        with self.density_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row_number, row in enumerate(reader, start=2):
                key = normalize_food_name(row["class_name"])
                try:
                    density = float(row["density_g_per_cm3"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid density data for '{key}' at row {row_number}.") from exc
                if not math.isfinite(density) or density <= 0:
                    raise ValueError(f"Invalid food density for '{key}' at row {row_number}.")
                records[key] = DensityInfo(
                    class_name=key,
                    density_g_per_cm3=density,
                    source=row.get("source", "").strip(),
                    notes=row.get("notes", "").strip(),
                )
        return records

    def list_classes(self) -> list[dict[str, Any]]:
        """Return sorted list of food classes with display labels."""
        class_names = set(self.nutrition_map) | set(self.NEAREST_NUTRITION_CLASS)
        return [
            {"class_name": key, "display_name": format_display_name(key)}
            for key in sorted(class_names)
        ]

    def _nutrition_class(self, food_name: str) -> str:
        key = normalize_food_name(food_name)
        return self.NEAREST_NUTRITION_CLASS.get(key, key)

    def get_per_100g(self, food_name: str) -> NutritionPer100g:
        key = self._nutrition_class(food_name)
        if key not in self.nutrition_map:
            raise KeyError(f"Unknown food class '{food_name}'.")
        return self.nutrition_map[key]

    def get_density(self, food_name: str) -> DensityInfo:
        normalized = normalize_food_name(food_name)
        key = self.NEAREST_DENSITY_CLASS.get(normalized, normalized)
        if key in self.density_map:
            return self.density_map[key]
        raise KeyError(f"No density profile is available for food class '{food_name}'.")

    def calculate(
        self,
        food_name: str,
        grams: float,
        grams_low: float | None = None,
        grams_high: float | None = None,
        confidence: float | None = None,
    ) -> dict[str, Any]:
        """Calculate estimated calories and macronutrients for a given weight in grams."""
        if not math.isfinite(grams) or grams < 0:
            raise ValueError("grams must be a finite non-negative number.")
        if (grams_low is None) != (grams_high is None):
            raise ValueError("grams_low and grams_high must be provided together.")
        if grams_low is not None and grams_high is not None:
            if not (math.isfinite(grams_low) and math.isfinite(grams_high)):
                raise ValueError("grams_low and grams_high must be finite numbers.")
            if grams_low < 0 or grams_low > grams or grams_high < grams:
                raise ValueError("Weight range must satisfy 0 <= grams_low <= grams <= grams_high.")
        if confidence is not None and (
            not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError("confidence must be a finite value between 0 and 1.")

        grams_value = round(float(grams), 1)
        grams_low_value = round(float(grams_low), 1) if grams_low is not None else None
        grams_high_value = round(float(grams_high), 1) if grams_high is not None else None
        if grams_low_value is not None and grams_high_value is not None:
            if not 0 <= grams_low_value <= grams_value <= grams_high_value:
                raise ValueError("Rounded weight range must contain the rounded portion weight.")

        entry = self.get_per_100g(food_name)

        def _scale(g: float) -> dict[str, float]:
            f = g / 100.0
            return {
                "kcal": round(entry.kcal * f, 1),
                "carbs_g": round(entry.carbs_g * f, 1),
                "protein_g": round(entry.protein_g * f, 1),
                "fat_g": round(entry.fat_g * f, 1),
            }

        mid = _scale(grams_value)
        result: dict[str, Any] = {
            "food": normalize_food_name(food_name),
            "display_name": format_display_name(normalize_food_name(food_name)),
            "grams": grams_value,
            "kcal": mid["kcal"],
            "carbs_g": mid["carbs_g"],
            "protein_g": mid["protein_g"],
            "fat_g": mid["fat_g"],
            "per_100g": {
                "kcal": entry.kcal,
                "carbs_g": entry.carbs_g,
                "protein_g": entry.protein_g,
                "fat_g": entry.fat_g,
            },
            "estimated": True,
            "disclaimer": (
                "Estimated values use approximate per-class averages. Calories use the "
                "database kcal value; macros are independently scaled and rounded, so "
                "their energy sum may differ. Verify against IFCT or USDA FoodData Central."
            ),
        }
        source = self.NUTRITION_SOURCES.get(entry.class_name)
        if source:
            result["nutrition_source"] = source

        matched_class = self._nutrition_class(food_name)
        if matched_class != normalize_food_name(food_name):
            result["nutrition_match"] = {
                "food": matched_class,
                "display_name": format_display_name(matched_class),
                "note": "Nutrition values are borrowed from the closest available food profile.",
            }

        if grams_low is not None and grams_high is not None:
            assert grams_low_value is not None and grams_high_value is not None
            low_vals = _scale(grams_low_value)
            high_vals = _scale(grams_high_value)
            result["ranges"] = {
                "grams": [grams_low_value, grams_high_value],
                "kcal": [low_vals["kcal"], high_vals["kcal"]],
                "carbs_g": [low_vals["carbs_g"], high_vals["carbs_g"]],
                "protein_g": [low_vals["protein_g"], high_vals["protein_g"]],
                "fat_g": [low_vals["fat_g"], high_vals["fat_g"]],
            }
        else:
            low_g = round(grams_value * 0.85, 1)
            high_g = round(grams_value * 1.15, 1)
            low_vals = _scale(low_g)
            high_vals = _scale(high_g)
            result["ranges"] = {
                "grams": [low_g, high_g],
                "kcal": [low_vals["kcal"], high_vals["kcal"]],
                "carbs_g": [low_vals["carbs_g"], high_vals["carbs_g"]],
                "protein_g": [low_vals["protein_g"], high_vals["protein_g"]],
                "fat_g": [low_vals["fat_g"], high_vals["fat_g"]],
            }

        if confidence is not None:
            result["confidence"] = round(float(confidence), 4)

        return result

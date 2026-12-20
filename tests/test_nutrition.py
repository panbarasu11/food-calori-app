"""Unit tests for nutrition and density lookup and portion scaling."""

from pathlib import Path
import pytest

from src.nutrition import NutritionCatalog, format_display_name, normalize_food_name


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def catalog() -> NutritionCatalog:
    return NutritionCatalog(
        nutrition_csv=PROJECT_ROOT / "nutrition" / "nutrition_per_100g.csv",
        density_csv=PROJECT_ROOT / "nutrition" / "food_density.csv",
    )


def test_catalog_loads_nutrition_and_density_classes(catalog: NutritionCatalog) -> None:
    assert len(catalog.nutrition_map) == 110
    assert len(catalog.density_map) == 101
    assert "pizza" in catalog.nutrition_map
    assert "samosa" in catalog.density_map


@pytest.mark.parametrize(
    ("food", "density_profile"),
    [
        ("dabeli", "hamburger"),
        ("dal", "hummus"),
        ("dosa", "pancakes"),
        ("kofta", "falafel"),
        ("naan", "garlic_bread"),
        ("paneer", "cheese_plate"),
        ("vadapav", "hamburger"),
    ],
)
def test_added_classifier_foods_have_nutrition_and_density_profiles(
    catalog: NutritionCatalog,
    food: str,
    density_profile: str,
) -> None:
    result = catalog.calculate(food, grams=100.0)

    assert result["food"] == food
    assert "nutrition_match" not in result
    assert catalog.get_density(food).class_name == density_profile


def test_calculate_nutrition_math(catalog: NutritionCatalog) -> None:
    res = catalog.calculate("pizza", grams=200.0, grams_low=170.0, grams_high=230.0, confidence=0.88)
    per100 = catalog.get_per_100g("pizza")

    assert res["food"] == "pizza"
    assert res["display_name"] == "Pizza"
    assert res["estimated"] is True
    assert res["kcal"] == pytest.approx(per100.kcal * 2.0, abs=0.1)
    assert res["carbs_g"] == pytest.approx(per100.carbs_g * 2.0, abs=0.1)
    assert res["protein_g"] == pytest.approx(per100.protein_g * 2.0, abs=0.1)
    assert res["fat_g"] == pytest.approx(per100.fat_g * 2.0, abs=0.1)
    assert res["ranges"]["kcal"] == [round(per100.kcal * 1.7, 1), round(per100.kcal * 2.3, 1)]
    assert res["confidence"] == 0.88


def test_indian_food_uses_labeled_nearest_nutrition_profile(catalog: NutritionCatalog) -> None:
    result = catalog.calculate("jalebi", grams=100.0)

    assert result["food"] == "jalebi"
    assert result["nutrition_match"]["food"] == "churros"
    assert result["kcal"] == catalog.get_per_100g("churros").kcal
    assert any(item["class_name"] == "jalebi" for item in catalog.list_classes())


@pytest.mark.parametrize(
    ("food", "expected", "density_profile", "source"),
    [
        ("masala_dosa", (164.6, 19.6, 3.3, 7.8), "pancakes", "ASC146"),
        ("dal_makhani", (74.0, 8.0, 3.3, 3.1), "hummus", "OSR139"),
    ],
)
def test_indian_dishes_use_direct_indb_nutrition_and_labeled_density_fallback(
    catalog: NutritionCatalog,
    food: str,
    expected: tuple[float, float, float, float],
    density_profile: str,
    source: str,
) -> None:
    result = catalog.calculate(food, grams=100.0)
    nutrition = catalog.get_per_100g(food)

    assert (nutrition.kcal, nutrition.carbs_g, nutrition.protein_g, nutrition.fat_g) == expected
    assert result["nutrition_source"].endswith(source)
    assert "nutrition_match" not in result
    assert catalog.get_density(food).class_name == density_profile


def test_negative_grams_raises(catalog: NutritionCatalog) -> None:
    with pytest.raises(ValueError):
        catalog.calculate("samosa", grams=-10.0)
    with pytest.raises(ValueError):
        catalog.calculate("samosa", grams=float("nan"))
    with pytest.raises(ValueError):
        catalog.calculate("samosa", grams=float("inf"))


def test_unknown_food_raises(catalog: NutritionCatalog) -> None:
    with pytest.raises(KeyError):
        catalog.calculate("nonexistent_dish_xyz", grams=100.0)


def test_unmapped_density_raises_instead_of_using_a_fabricated_default(catalog: NutritionCatalog) -> None:
    with pytest.raises(KeyError):
        catalog.get_density("custom_dish")


def test_calculate_rejects_invalid_ranges_and_confidence(catalog: NutritionCatalog) -> None:
    with pytest.raises(ValueError):
        catalog.calculate("pizza", 100.0, grams_low=110.0, grams_high=120.0)
    with pytest.raises(ValueError):
        catalog.calculate("pizza", 100.0, grams_low=-1.0, grams_high=120.0)
    with pytest.raises(ValueError):
        catalog.calculate("pizza", 100.0, grams_low=80.0)
    with pytest.raises(ValueError):
        catalog.calculate("pizza", 100.0, confidence=1.1)


def test_nutrition_uses_the_same_rounded_weight_it_returns(catalog: NutritionCatalog) -> None:
    result = catalog.calculate("pizza", 100.04)
    per100 = catalog.get_per_100g("pizza")

    assert result["grams"] == 100.0
    assert result["kcal"] == round(per100.kcal, 1)


def test_name_helpers() -> None:
    assert normalize_food_name("Spaghetti Carbonara") == "spaghetti_carbonara"
    assert format_display_name("spaghetti_carbonara") == "Spaghetti Carbonara"

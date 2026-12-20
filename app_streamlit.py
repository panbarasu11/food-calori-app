"""Streamlit prototype reusing the exact same inference, nutrition, and DB modules."""

from __future__ import annotations

import base64
import io
from datetime import date

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.config import AppConfig
from src.db import add_log, delete_log, get_history, get_summary, init_db
from src.portion import InferencePipeline


st.set_page_config(
    page_title="PlateScale AI — Food Recognition & Calorie Estimation",
    page_icon="🍽️",
    layout="wide",
)


@st.cache_resource
def get_pipeline() -> tuple[AppConfig, InferencePipeline]:
    cfg = AppConfig.from_env()
    init_db(cfg.db_path)
    return cfg, InferencePipeline(cfg)


def _decode_data_uri(data_uri: str) -> Image.Image:
    encoded = data_uri.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


def main() -> None:
    cfg, pipeline = get_pipeline()
    st.title("PlateScale AI — Food Recognition & Portion Estimation")
    st.caption(
        "Tip: Place a coin (Rs 5/10) or credit card next to the plate and shoot from above for better accuracy."
    )

    tab_scan, tab_dash = st.tabs(["Scan Food", "Daily Dashboard"])
    classes = [c["class_name"] for c in pipeline.catalog.list_classes()]

    with tab_scan:
        uploaded = st.file_uploader("Upload or capture a food photo", type=["jpg", "jpeg", "png", "webp"])
        cam_img = st.camera_input("Or capture with camera")
        src_file = cam_img or uploaded

        if src_file is None:
            st.session_state.pop("last_result", None)
            st.session_state.pop("last_file_sig", None)
        else:
            file_sig = (getattr(src_file, "name", None), getattr(src_file, "size", None))
            if st.session_state.get("last_file_sig") != file_sig:
                st.session_state.pop("last_result", None)
                for key in list(st.session_state.keys()):
                    if key.startswith(("food_", "grams_", "previous_food_", "measured_")):
                        st.session_state.pop(key, None)
                st.session_state["last_file_sig"] = file_sig

            image = ImageOps.exif_transpose(Image.open(src_file)).convert("RGB")
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Uploaded Photo", use_container_width=True)

            if st.button("Analyze Portion & Nutrition", type="primary"):
                with st.spinner("Running classification, segmentation, depth & scale calibration..."):
                    st.session_state["last_result"] = pipeline.estimate_portion(image)

            res = st.session_state.get("last_result")
            if res:
                with col2:
                    overlay_img = _decode_data_uri(res["combined_mask_overlay"])
                    st.image(overlay_img, caption="Segmented Food Mask Overlay", use_container_width=True)

                cal = res["calibration"]
                if cal["calibrated"]:
                    st.success(f"Calibrated ({cal['reference_type']}): {cal['px_per_cm']} px/cm")
                else:
                    st.warning(f"Low calibration confidence: {cal['notes']}")

                if not res["items"]:
                    st.warning("No food items were detected in this photo.")

                for idx, item in enumerate(res["items"]):
                    st.subheader(f"Detected Item #{idx + 1}: {item['display_name']}")
                    if item.get("portion_warning"):
                        st.warning(item["portion_warning"])
                    predictions = item.get("top_predictions", [])[:3]
                    if predictions:
                        st.caption(
                            "Top 3 food matches: "
                            + " · ".join(
                                f"{pred['display_name']} ({pred['confidence']:.1%})"
                                for pred in predictions
                            )
                        )
                    source = predictions[0].get("prediction_source", "clip") if predictions else "clip"
                    score_label = "Ensemble" if source == "clip+trained_head" else "CLIP"
                    st.caption(
                        f"{score_label} match score: {item['confidence']:.1%} "
                        "(relative to the candidate labels)"
                    )
                    if item["low_confidence"]:
                        st.warning(
                            f"Low CLIP match score ({item['confidence']:.0%}). "
                            "Please confirm or select another dish."
                        )

                    c1, c2 = st.columns(2)
                    default_idx = classes.index(item["food"]) if item["food"] in classes else 0
                    chosen_food = c1.selectbox(
                        f"Food Class (Item #{idx + 1})",
                        options=classes,
                        index=default_idx,
                        key=f"food_{idx}",
                    )
                    grams_key = f"grams_{idx}"
                    previous_food_key = f"previous_food_{idx}"
                    if grams_key not in st.session_state:
                        st.session_state[grams_key] = float(item["grams"])
                    if st.session_state.get(previous_food_key) != chosen_food:
                        new_density = pipeline.catalog.get_density(chosen_food).density_g_per_cm3
                        st.session_state[grams_key] = round(item["volume_cm3"] * new_density, 1)
                        st.session_state[previous_food_key] = chosen_food
                    slider_max = max(2500.0, float(item["grams"]), st.session_state[grams_key])
                    chosen_grams = c2.slider(
                        f"Estimated Weight (g) [range {item['grams_low']}–{item['grams_high']} g]",
                        min_value=10.0,
                        max_value=slider_max,
                        step=5.0,
                        key=grams_key,
                    )
                    selected_density_info = pipeline.catalog.get_density(chosen_food)
                    selected_density = selected_density_info.density_g_per_cm3
                    selected_volume = chosen_grams / selected_density
                    selected_height = selected_volume / item["area_cm2"]
                    st.caption(
                        f"Area {item['area_cm2']} cm² × equivalent height "
                        f"{selected_height:.4f} cm = {selected_volume:.4f} cm³; "
                        f"density {selected_density} g/cm³ ({selected_density_info.class_name} profile) "
                        f"→ {chosen_grams} g. "
                        f"Depth-height prior: {item['depth_height_prior_cm']} cm."
                    )
                    measured_weight = st.checkbox(
                        "I verified this weight using a scale",
                        key=f"measured_{idx}",
                    )
                    nutr = pipeline.catalog.calculate(
                        chosen_food,
                        chosen_grams,
                        grams_low=max(5.0, chosen_grams * item["grams_low"] / item["grams"]),
                        grams_high=chosen_grams * item["grams_high"] / item["grams"],
                        confidence=item["confidence"],
                    )
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Estimated Calories", f"{nutr['kcal']} kcal")
                    m2.metric("Carbs", f"{nutr['carbs_g']} g")
                    m3.metric("Protein", f"{nutr['protein_g']} g")
                    m4.metric("Fat", f"{nutr['fat_g']} g")
                    st.caption(
                        f"Estimated range: {nutr['ranges']['kcal'][0]}–{nutr['ranges']['kcal'][1]} kcal · "
                        f"Carbs {nutr['ranges']['carbs_g'][0]}–{nutr['ranges']['carbs_g'][1]} g · "
                        f"Protein {nutr['ranges']['protein_g'][0]}–{nutr['ranges']['protein_g'][1]} g · "
                        f"Fat {nutr['ranges']['fat_g'][0]}–{nutr['ranges']['fat_g'][1]} g"
                    )
                    st.caption(nutr["disclaimer"])
                    if nutr.get("nutrition_match"):
                        st.warning(
                            f"Nutrition profile is mapped to {nutr['nutrition_match']['display_name']}."
                        )

                    if st.button(f"Add {chosen_food} to today", key=f"save_{idx}"):
                        add_log(
                            db_path=cfg.db_path,
                            food_name=chosen_food,
                            grams=nutr["grams"],
                            grams_low=nutr["ranges"]["grams"][0],
                            grams_high=nutr["ranges"]["grams"][1],
                            kcal=nutr["kcal"],
                            carbs_g=nutr["carbs_g"],
                            protein_g=nutr["protein_g"],
                            fat_g=nutr["fat_g"],
                            confidence=item["confidence"],
                            calibrated=item["calibrated"],
                            measurement_source="measured" if measured_weight else "estimated",
                        )
                        source_label = "Measured" if measured_weight else "Estimated"
                        st.success(
                            f"Saved {source_label.lower()} {chosen_food} ({nutr['grams']} g) to history!"
                        )

    with tab_dash:
        sel_date = st.date_input("Select Date", value=date.today()).isoformat()
        summary = get_summary(cfg.db_path, date_str=sel_date, days=7)
        totals = summary["totals"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Calories", f"{totals['kcal']} kcal")
        k2.metric("Carbs", f"{totals['carbs_g']} g")
        k3.metric("Protein", f"{totals['protein_g']} g")
        k4.metric("Fat", f"{totals['fat_g']} g")

        trend_df = pd.DataFrame(summary["trend_7d"])
        st.bar_chart(trend_df.set_index("date")["kcal"])

        entries = get_history(cfg.db_path, date_str=sel_date)
        st.subheader("Logged Meals")
        for row in entries:
            c_info, c_del = st.columns([5, 1])
            c_info.write(
                f"**{row['food_name']}** — {row['grams']} g | {row['kcal']} kcal "
                f"(C: {row['carbs_g']}g, P: {row['protein_g']}g, F: {row['fat_g']}g) "
                f"— {row['measurement_source'].title()}"
            )
            if c_del.button("Delete", key=f"del_{row['id']}"):
                delete_log(cfg.db_path, row["id"])
                st.rerun()


if __name__ == "__main__":
    main()

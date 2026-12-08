"""Run from bundle root: python -m streamlit run garment_app/streamlit_app.py."""

import logging
from pathlib import Path
from pickle import UnpicklingError
import sys

# Streamlit executes this file directly; the existing predictor uses package imports.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "camou_pipeline" / "src"))

import streamlit as st
from PIL import Image

from garment_app.streamlit_preview import (
    Artifacts, Inspection, SharedPredictor, annotated_preview, decode_upload, native_crop,
)
from garment_app.web import APIError

UNSURE_PATTERN = "Unsure"


@st.cache_resource(max_entries=1, show_spinner=False)
def cpu_predictor(artifacts: Artifacts) -> SharedPredictor:
    """Cache models only; the wrapper serializes every use across all sessions."""
    from garment_app.predict import load_predictor

    return SharedPredictor(load_predictor(artifacts.detector, artifacts.pattern, artifacts.policy))


def clear_inspection() -> None:
    """Invalidate both the result and its selection when analysis inputs change."""
    st.session_state.pop("inspection", None)
    st.session_state.pop("detection_table", None)


def show_inspection(result: Inspection) -> None:
    """Render selection from session pixels; this path never invokes a model."""
    st.divider()
    st.subheader("Inspect garments")
    if not result.detections:
        st.info("No garments detected. Try a clearer product photo. No whole-image classification was performed.")
        with Image.frombytes("RGB", result.size, result.pixels) as image:
            st.image(image, caption="Native product photo; no detections.", width="stretch")
        return

    st.caption("Select one table row to inspect its crop. Box numbers match the full photo. Selection does not run the models again.")
    # Reserve the image region above the table; its contents use this run's selection.
    images = st.container()
    event = st.dataframe(
        [{"Box": number, "Item": detection.item,
          "Pattern": detection.pattern if detection.pattern is not None else UNSURE_PATTERN,
          "Native XYXY (pixels)": ", ".join(f"{v:.1f}" for v in detection.box)}
         for number, detection in enumerate(result.detections, 1)],
        key="detection_table", on_select="rerun", selection_mode="single-row",
        hide_index=True, width="stretch",
    )
    rows = event.selection.rows
    selected = rows[0] if rows else 0
    detection = result.detections[selected]
    with images:
        context, detail = st.columns([1, 1], gap="large")
        with Image.frombytes("RGB", result.size, result.pixels) as image:
            with context:
                st.markdown("### Full photo")
                with annotated_preview(image, result.detections) as preview:
                    st.image(preview, caption=f"{image.width} × {image.height} native pixels · {len(result.detections)} detections", width="stretch")
            with detail:
                st.markdown(f"### Box {selected + 1} · {detection.item}")
                st.write(f"Pattern: **{detection.pattern if detection.pattern is not None else UNSURE_PATTERN}**")
                with native_crop(image, detection) as crop:
                    st.image(crop, caption=f"Native crop · {crop.width} × {crop.height} pixels · no overlay", width="stretch")
    st.caption("Provisional labels, not human-verified results. Garments may be missed and patterns may be wrong. Scores are not calibrated probabilities. DINOv2 chooses one of five patterns by default; the minimum pattern score or an optional operator policy can return Unsure for low evidence. Unsure does not mean non-camouflage and is not proof that a pattern is outside the database. Verified crop explanations are unavailable.")


def main() -> None:
    st.set_page_config(page_title="Garment inspection", layout="wide")
    st.title("Garment inspection")
    st.write("Inspect garment and pattern predictions in a catalog product photo.")
    st.markdown("[Download the corresponding source (AGPL-3.0)](https://github.com/Kaito1223/garment-catalog-source/archive/refs/tags/v1.1.0.zip)")
    upload = st.file_uploader(
        "Product photo", type=["jpg", "jpeg", "png", "webp"],
        help="Maximum 8 MiB, 8 million pixels, 8192 pixels per side. Still images only.",
        key="product_photo", on_change=clear_inspection,
    )
    st.caption("Maximum 8 MiB and 8 million pixels. Native image orientation is preserved; EXIF rotation is ignored.")
    min_pattern_score = st.slider(
        "Minimum pattern score", min_value=0, max_value=100, value=0, step=1,
        key="min_pattern_score", on_change=clear_inspection,
    )
    st.caption("Scores are not calibrated probabilities. 0 adds no cutoff; higher values can return Unsure. Unsure does not mean non-camouflage and is not proof that a pattern is outside the database. Changing the cutoff clears results; select Analyze photo to run again.")
    submitted = st.button("Analyze photo", type="primary", disabled=upload is None)
    st.caption("Session memory only. No application disk storage, feedback collection, or cross-session image cache. Remove the upload when finished.")
    with st.expander("Scope and model limitations"):
        st.write("Catalog clothing and textiles only; no operational person analysis or camouflage evasion. Provisional models may miss garments or mislabel patterns, pending independent semantic review. DINOv2 chooses one of five patterns by default. The minimum pattern score and an optional operator score and margin policy can return Unsure for low evidence. Unsure does not mean non-camouflage and is not proof that a pattern is outside the database. Scores are not calibrated probabilities. Verified crop explanations are unavailable.")
    if upload is None:
        clear_inspection()
        st.info("Choose a product photo, then select Analyze photo to inspect its garments.")
        return
    if not submitted:
        result: Inspection | None = st.session_state.get("inspection")
        if result is not None:
            show_inspection(result)
        else:
            st.info("Photo ready. Select Analyze photo to run the CPU models.")
        return
    clear_inspection()
    try:
        with decode_upload(upload.getvalue()) as image:
            try:
                with st.spinner("Loading CPU models..."):
                    predictor = cpu_predictor(Artifacts.configured())
            except (OSError, ValueError, RuntimeError, EOFError, ImportError, UnpicklingError):
                logging.getLogger(__name__).exception("CPU model initialization failed")
                st.error("CPU models are unavailable. Check the Streamlit server logs for the startup error, then retry.")
                return
            with st.spinner("Analyzing photo on CPU..."):
                # Predictor mutations must not alter the displayed source pixels.
                with image.copy() as model_input:
                    if min_pattern_score:
                        detections = predictor(model_input, min_pattern_score=min_pattern_score / 100)
                    else:
                        detections = predictor(model_input)
            # Validate model geometry before committing any session result.
            with annotated_preview(image, detections) as preview:
                result = Inspection(image.tobytes(), image.size, detections)
            st.session_state.inspection = result
            show_inspection(result)
    except APIError as error:
        st.error(error.message)
    except (OSError, ValueError, RuntimeError, EOFError):
        st.error("Prediction failed. Retry with another product photo; contact the operator if it persists.")


if __name__ == "__main__":
    main()

"""Run from bundle root: python -m streamlit run garment_app/streamlit_app.py."""

import logging
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError
import sys
from typing import Final

# Streamlit executes this file directly; the existing predictor uses package imports.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "camou_pipeline" / "src"))

import streamlit as st
from PIL import Image

from garment_app.streamlit_catalog_review import show_correction, show_moderation
from garment_app.streamlit_review_access import ReviewAccess, configured_review
from garment_app.streamlit_preview import (
    Artifacts, Inspection, SharedPredictor, annotated_preview, decode_upload_with_size, native_crop,
)
from garment_app.streamlit_sign_in_setup import show_sign_in_setup
from garment_app.web import APIError, RuntimePattern

UNSURE_PATTERN = "Unsure"
SOURCE_OFFER: Final = (
    "[Download the corresponding source (AGPL-3.0)]"
    "(https://github.com/Kaito1223/garment-catalog-source/archive/refs/tags/v1.4.0.zip)"
)


def pattern_display(pattern: RuntimePattern | None) -> str:
    if pattern is None:
        return UNSURE_PATTERN
    return "Plain clothing" if pattern == "plain_clothing" else pattern


@st.cache_resource(max_entries=1, show_spinner=False)
def cpu_predictor(artifacts: Artifacts) -> SharedPredictor:
    """Cache models only; the wrapper serializes every use across all sessions."""
    from garment_app.predict import load_predictor

    return SharedPredictor(load_predictor(artifacts.detector, artifacts.pattern, artifacts.policy))


def clear_inspection() -> None:
    """Invalidate both the result and its selection when analysis inputs change."""
    st.session_state.pop("inspection", None)
    st.session_state.pop("detection_table", None)
    st.session_state.pop("catalog_correction_target", None)


def show_inspection(result: Inspection, review: ReviewAccess | None = None) -> None:
    """Render selection from session pixels; this path never invokes a model."""
    st.header("Inspect garments")
    original_size = result.source_size
    resized = original_size is not None and original_size != result.size
    if original_size is not None and resized:
        st.caption(
            f"Original upload: {original_size[0]} × {original_size[1]} pixels. "
            f"Processed photo: {result.size[0]} × {result.size[1]} pixels after proportional resizing. "
            "Boxes, XYXY coordinates and crops use processed-photo pixels, not original-upload pixels."
        )
    if not result.detections:
        st.info("No garments detected. Try a clearer product photo. No whole-image classification was performed.")
        with Image.frombytes("RGB", result.size, result.pixels) as image:
            st.image(
                image, caption="Processed product photo; no detections." if resized else "Native product photo; no detections.",
                alt="Uploaded product photo without any detected garments", width="content",
            )
        return

    st.caption("Provisional labels, not human-verified results. Garments may be missed and patterns may be wrong.")
    coordinate_label = "Processed XYXY (pixels)" if resized else "Native XYXY (pixels)"
    coordinates = [", ".join(f"{v:.1f}" for v in detection.box) for detection in result.detections]
    context, detail = st.columns([1, 1], gap="medium")
    with Image.frombytes("RGB", result.size, result.pixels) as image:
        with context:
            st.subheader("Full photo")
            with annotated_preview(image, result.detections) as preview:
                st.image(
                    preview, caption=f"{image.width} × {image.height} {'processed' if resized else 'native'} pixels · {len(result.detections)} detections",
                    alt="Product photo with numbered garment boxes matching the detection rows", width="content",
                )
        with detail:
            st.subheader("Select a garment")
            st.caption("Choose a row to see its crop. Box numbers match the full photo.")
            event = st.dataframe(
                [{"Box": number, "Item": detection.item,
                  "Pattern": pattern_display(detection.pattern), coordinate_label: xyxy}
                 for number, (detection, xyxy) in enumerate(zip(result.detections, coordinates, strict=True), 1)],
                key="detection_table", on_select="rerun", selection_mode="single-row",
                hide_index=True, width="stretch", alt="Detected garments by box number, with predicted labels and image coordinates",
            )
            rows = event.selection.rows
            selected = rows[0] if rows else 0
            detection = result.detections[selected]
            st.subheader(f"Box {selected + 1} · {detection.item}")
            st.write(f"Pattern: **{pattern_display(detection.pattern)}**")
            st.caption(f"{coordinate_label}: {coordinates[selected]}")
            with native_crop(image, detection) as crop:
                st.image(
                    crop, caption=f"{'Processed-photo' if resized else 'Native'} crop · {crop.width} × {crop.height} pixels · no overlay",
                    alt=f"Unmarked crop of box {selected + 1}: {detection.item}", width="content",
                )
            if review is not None:
                show_correction(review, result, selected)


def main() -> None:
    st.set_page_config(page_title="Garment inspection", layout="wide")
    if show_sign_in_setup(SOURCE_OFFER):
        return
    review = configured_review()
    if review is not None:
        view = st.sidebar.radio("Catalog tools", ("Inspection", "Moderation"), key="catalog_view")
        if view == "Moderation":
            st.markdown(SOURCE_OFFER)
            show_moderation(review)
            return
    st.title("Garment inspection")
    st.write("Review provisional garment and pattern predictions for a clothing or textile product photo.")
    st.markdown(SOURCE_OFFER)
    photo, settings = st.columns([1, 1], gap="medium")
    with photo:
        upload = st.file_uploader(
            "Product photo", type=["jpg", "jpeg", "png", "webp"],
            key="product_photo", on_change=clear_inspection,
        )
        st.caption("One still image: 8 MiB, 24 million pixels and 12,288 pixels per side maximum.")
    with settings:
        min_pattern_score = st.slider(
            "Minimum pattern score", min_value=0, max_value=100, value=0, step=1,
            key="min_pattern_score", on_change=clear_inspection,
        )
        st.caption("0 adds no cutoff. Changing the score clears results; analyze again to apply it.")
        submitted = st.button("Analyze photo", type="primary", disabled=upload is None)
    if review is None:
        st.caption("Uploads stay in session memory only. Remove the photo when finished.")
    else:
        st.caption("Full uploads stay in session memory. A selected crop is stored only if you submit it with consent.")
    with st.expander("Scope and model limitations"):
        if review is None:
            st.write("Catalog clothing and textiles only; no operational person analysis or camouflage evasion. The app does not write uploads to disk, collect feedback, or cache images across sessions.")
        else:
            st.write("Catalog clothing and textiles only; no operational person analysis or camouflage evasion. The app does not save full uploads or cache them across sessions.")
        st.write("Photos above 8 million pixels or 8192 pixels per side are resized proportionally; smaller photos stay unchanged. Native orientation is preserved; EXIF rotation is ignored.")
        st.write("The default DINOv2 model chooses among six labels, including Plain clothing. A score cutoff or optional operator policy can return Unsure: no accepted pattern label, not evidence that the pattern is outside the database or that the garment is non-camouflage. Scores are not calibrated probabilities, and cutoffs have not been validated for the six-label model. Verified crop explanations are unavailable.")
    if upload is None:
        clear_inspection()
        return
    if not submitted:
        result: Inspection | None = st.session_state.get("inspection")
        if result is not None:
            show_inspection(result, review)
        else:
            st.caption("Photo ready. Select Analyze photo to run the CPU models.")
        return
    clear_inspection()
    try:
        raw = upload.getvalue()
        decoded, original_size = decode_upload_with_size(raw)
        with decoded as image:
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
                result = Inspection(image.tobytes(), image.size, detections, source_size=original_size,
                                    raw_sha256=sha256(raw).hexdigest() if review is not None else None)
            st.session_state.inspection = result
            show_inspection(result, review)
    except APIError as error:
        st.error(error.message)
    except (OSError, ValueError, RuntimeError, EOFError):
        st.error("Prediction failed. Retry with another product photo; contact the operator if it persists.")


if __name__ == "__main__":
    main()

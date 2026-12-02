"""Qalam demo: draw or upload an Arabic character and inspect the prediction.

Run with:
    streamlit run app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import load_ahcd  # noqa: E402
from src.inference import load_cnn, predict_proba, preprocess_character, top_k  # noqa: E402

st.set_page_config(page_title="Qalam — Arabic Character Recognition",
                   page_icon="✒", layout="wide")

st.markdown(
    """
    <style>
      html, body, .stApp, .stApp p, .stApp li, .stApp label,
      .stApp h1, .stApp h2, .stApp h3, .stApp h4,
      .stApp div[data-testid="stMarkdownContainer"] {
          font-family: Georgia, "Times New Roman", serif !important;
          color: #111111;
      }
      .stApp { background-color: #ffffff; }
      h1 { font-size: 2.4rem; margin-bottom: 0.1rem;
           letter-spacing: -0.01em; }
      .subtle { color: #555555; font-size: 0.95rem; }
      .rule { border-top: 1px solid #111111; margin: 0.7rem 0 1.2rem 0; }
      .result-box { border: 1px solid #111111; padding: 0.9rem 1.1rem;
                    margin-top: 0.4rem; }
      .big-glyph { font-family: "Noto Naskh Arabic", "Amiri", "Segoe UI", serif;
                   font-size: 3.2rem; line-height: 1.1; }
      .bar-track { background: #eeeeee; height: 10px; width: 100%; }
      .bar-fill { background: #111111; height: 10px; }
      .mono { font-family: "Courier New", monospace; font-size: 0.85rem; }
      div.stButton > button {
          border: 1px solid #111111; border-radius: 0; background: #ffffff;
          color: #111111; padding: 0.35rem 1.1rem;
      }
      div.stButton > button:hover { background: #111111; color: #ffffff; }
      .stTabs [data-baseweb="tab"] { font-family: Georgia, serif; }
      [data-testid="stToolbar"], [data-testid="stAppDeployButton"],
      [data-testid="stDecoration"], #MainMenu, footer {
          visibility: hidden; height: 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_cnn()


@st.cache_data(show_spinner=False)
def get_reference_image() -> str:
    return str(ROOT / "results" / "figures" / "fig_samples.png")


def probability_bars(items: list[tuple[str, float]]) -> None:
    rows = []
    for name, prob in items:
        rows.append(
            f'<div style="margin:0.35rem 0 0.7rem 0;">'
            f'<div style="display:flex;justify-content:space-between;">'
            f'<span>{name}</span><span class="mono">{prob*100:5.1f}%</span></div>'
            f'<div class="bar-track"><div class="bar-fill" '
            f'style="width:{max(1.0, prob*100):.1f}%"></div></div></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def show_prediction(image32: np.ndarray, threshold: float) -> None:
    model, device, mean, std = get_model()
    probs = predict_proba(model, image32, device, mean, std)
    items = top_k(probs, 3)
    predicted = items[0][0]
    index = config.CLASS_NAMES.index(predicted)

    left, right = st.columns([1, 1.6])
    with left:
        st.markdown("**Model input (32 × 32)**")
        st.image(Image.fromarray(image32).resize((192, 192), Image.NEAREST),
                 clamp=True, width=192)
    with right:
        st.markdown("**Top-3 predictions**")
        st.markdown(
            f'<div class="result-box"><span class="big-glyph">'
            f'{config.CLASS_NAMES_AR[index]}</span> &nbsp; '
            f'<b>{predicted}</b> &nbsp; '
            f'<span class="mono">p = {items[0][1]:.3f}</span></div>',
            unsafe_allow_html=True,
        )
        probability_bars(items)
        if items[0][1] < threshold:
            st.markdown(
                '<div style="border-left:3px solid #111;padding:0.35rem 0.7rem;'
                'margin-top:0.6rem;">Low confidence. In a form-digitisation '
                'workflow this sample would be routed to a human reviewer.'
                '</div>', unsafe_allow_html=True)
        else:
            st.caption(f"Confidence threshold: {threshold:.2f}. "
                       "Prediction accepted automatically.")


def main() -> None:
    st.markdown("# Qalam")
    st.markdown(
        '<div class="subtle">Writer-independent recognition of isolated Arabic '
        'handwritten characters &nbsp;·&nbsp; Machine Learning Project</div>',
        unsafe_allow_html=True)
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### About")
        st.markdown(
            "Qalam is a small convolutional network trained on the AHCD "
            "dataset (16,800 characters from 60 writers). The test split "
            "contains writers that were never seen during training."
        )
        st.markdown(
            f"**Test accuracy:** 98.1%  \n"
            f"**Top-3 accuracy:** 99.8%  \n"
            f"**Parameters:** 290,492"
        )
        st.markdown("---")
        threshold = st.slider("Confidence threshold", 0.20, 0.95, 0.60, 0.05)
        st.caption(
            "Predictions below the threshold are flagged for manual review. "
            "This is the selective-prediction setting studied in the report."
        )
        st.markdown("---")
        with st.expander("Class reference"):
            st.image(get_reference_image(), width="stretch")

    draw_tab, upload_tab, example_tab, about_tab = st.tabs(
        ["Draw", "Upload", "Test examples", "How it works"])

    with draw_tab:
        st.markdown("Draw one isolated Arabic letter on the black canvas. "
                    "Use a finger, a mouse or a pen; the drawing is cropped "
                    "and rescaled to match the dataset before prediction.")
        canvas = st_canvas(
            fill_color="rgba(0, 0, 0, 1)",
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=300,
            width=300,
            drawing_mode="freedraw",
            stroke_width=24,
            return_image_data=True,
            key="canvas",
        )
        if canvas.image_data is not None:
            drawn = np.asarray(canvas.image_data).astype(np.uint8)
            # The component returns a transparent canvas when untouched.
            if np.asarray(canvas.image_data)[..., 3].max() > 0:
                image32 = preprocess_character(drawn)
                if image32.max() > 0:
                    show_prediction(image32, threshold)
                else:
                    st.info("Draw a character to see a prediction.")
            else:
                st.info("Draw a character to see a prediction.")

    with upload_tab:
        st.markdown("Upload a scan or a photograph of a single character. "
                    "Light backgrounds are inverted automatically.")
        uploaded = st.file_uploader("Image file", type=["png", "jpg", "jpeg",
                                                        "bmp", "webp"])
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded image", width=280)
            image32 = preprocess_character(np.asarray(image))
            if image32.max() > 0:
                show_prediction(image32, threshold)
            else:
                st.error("No ink was detected in the uploaded image.")

    with example_tab:
        st.markdown("Try a real image from the writer-disjoint test set.")
        data = load_ahcd()
        choice = st.selectbox(
            "Character class", config.CLASS_NAMES,
            format_func=lambda name: f"{config.CLASS_NAMES.index(name)+1}. {name}")
        cls = config.CLASS_NAMES.index(choice)
        candidates = np.flatnonzero(data["y_test"] == cls)
        pick = int(st.session_state.get("example_pick", 0)) % len(candidates)
        if st.button("Show another example"):
            st.session_state["example_pick"] = pick + 1
            pick = (pick + 1) % len(candidates)
        raw_image = data["x_test"][candidates[pick]]
        image32 = preprocess_character(raw_image)
        st.image(Image.fromarray(raw_image).resize((192, 192), Image.NEAREST),
                 caption=f"Test image of {choice}", width=192)
        show_prediction(image32, threshold)

    with about_tab:
        st.markdown(
            """
            **Pipeline.** The drawing is converted to grayscale, the ink is
            cropped, rescaled to roughly the scale used in AHCD, and centred
            on a 32 × 32 black canvas. The CNN then returns a distribution
            over the 28 Arabic letters.

            **Architecture.** Three convolutional blocks (32, 64 and 128
            channels), each with two 3 × 3 convolutions, batch normalisation,
            ReLU, 2 × 2 max pooling and dropout, followed by global average
            pooling and a linear classifier. Training used AdamW, a cosine
            learning-rate schedule, label smoothing and mild affine
            augmentation.

            **Why report confidence?** A recogniser that is always forced to
            answer will silently propagate errors into a digitised document.
            The confidence threshold lets a downstream system defer uncertain
            characters to a person, which is the selective-prediction analysis
            in Section 5 of the report.
            """
        )
        st.markdown(
            "Dataset: El-Sawy, Loey and El-Bakry, *Arabic Handwritten "
            "Characters Recognition using Convolutional Neural Network*, "
            "WSEAS Transactions on Computer Research, 2017."
        )


if __name__ == "__main__":
    main()

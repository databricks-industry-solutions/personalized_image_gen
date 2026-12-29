"""Databricks App: generate images of the designer chairs with the fine-tuned FLUX.2 [klein] model.

The app runs as its own service principal. Its resource (app.yaml) grants CAN_QUERY on the
Model Serving endpoint that hosts the model; image generation runs on the endpoint's GPU.
"""
import base64
import io
import logging
import os
import time

import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config
from PIL import Image

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Personalized image generation", page_icon="🪑", layout="wide")

ENDPOINT = os.getenv("PIG_ENDPOINT_NAME", "flux2-klein-chair")

# The unique tokens the model was fine-tuned on (one per chair in images/chair/)
CHAIRS = {
    "bcnchr": "black tufted leather lounge chair",
    "emslng": "black leather lounge chair with a wooden shell",
    "hsmnchr": "brown tufted leather armchair on a chrome frame",
    "rckchr": "white molded shell armchair on wooden legs",
    "wdnchr": "green wooden armchair",
}
IDEAS = [
    "made of red velvet in a sunny living room",
    "in a minimalist Scandinavian office",
    "on a beach at sunset",
    "made of transparent glass in a museum",
]


@st.cache_resource
def workspace_client() -> WorkspaceClient:
    # Generating an image takes longer than the SDK's default 60-second read timeout
    return WorkspaceClient(config=Config(http_timeout_seconds=300))


def endpoint_state() -> str:
    try:
        state = workspace_client().serving_endpoints.get(ENDPOINT).state
        return f"{state.ready.value if state.ready else 'UNKNOWN'} ({state.config_update.value if state.config_update else ''})"
    except Exception:  # the status line is informational only
        return "unknown"


def generate(prompt: str, steps: int, guidance: float, seed: int) -> tuple[Image.Image, str]:
    """Returns the image and the adapter the model used (empty: the base model)."""
    response = workspace_client().serving_endpoints.query(
        name=ENDPOINT,
        dataframe_records=[{"prompt": prompt, "num_inference_steps": steps, "guidance_scale": guidance, "seed": seed}],
    )
    prediction = response.predictions[0]
    return Image.open(io.BytesIO(base64.b64decode(prediction["image"]))), prediction.get("adapter", "")


st.title("🪑 Personalized image generation")
st.caption(
    "A FLUX.2 [klein] model fine-tuned with DreamBooth LoRA on photos of five designer chairs (one adapter per chair). "
    "Use a chair's token in the prompt to put that chair in a new color, material or setting; "
    "remove the token to compare with the base model."
)

with st.sidebar:
    st.subheader("Chair")
    token = st.radio("Token", list(CHAIRS), format_func=lambda t: f"{t} — {CHAIRS[t]}")
    st.subheader("Settings")
    steps = st.slider("Inference steps", 10, 50, 28, help="More steps: more detail, slower")
    guidance = st.slider("Guidance scale", 1.0, 8.0, 4.0, 0.5, help="How closely the image follows the prompt")
    seed = st.number_input("Seed", 0, 2**31 - 1, 0, help="Same prompt and seed give the same image")
    st.caption(f"Endpoint `{ENDPOINT}`: {endpoint_state()}")

idea = st.selectbox("Start from an idea", IDEAS)
prompt = st.text_area("Prompt", f"A photo of a {token} chair {idea}", height=80)

if st.button("Generate", type="primary", disabled=not prompt.strip()):
    with st.spinner("Generating... the first image after an idle period can take several minutes while the endpoint starts"):
        start = time.perf_counter()
        try:
            image, adapter = generate(prompt.strip(), steps, guidance, int(seed))
        except Exception:
            logger.exception("Image generation failed")
            st.error("The image could not be generated. If the endpoint was idle, it may still be starting: try again in a few minutes.")
        else:
            st.session_state.setdefault("gallery", []).insert(0, (prompt.strip(), image, adapter, time.perf_counter() - start))

for i, (text, image, adapter, seconds) in enumerate(st.session_state.get("gallery", [])):
    model = f"fine-tuned on {adapter}" if adapter else "base model (no chair token in the prompt)"
    st.image(image, caption=f"{text} · {model} · {seconds:.0f} s", width=640)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    st.download_button("Download", buf.getvalue(), file_name=f"chair_{i}.png", mime="image/png", key=f"download_{i}")
    st.divider()

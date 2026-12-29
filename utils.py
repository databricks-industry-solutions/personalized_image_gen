"""Helpers shared by the notebooks: catalog setup, image handling, captioning and the training job.

Nothing here imports torch, so the module also works on CPU compute and in the unit tests.
"""
import base64
import io
import json
import os
import time
from typing import Iterable, Optional

from PIL import Image, ImageOps

import config


# ---------------------------------------------------------------- Unity Catalog
def ensure_catalog(spark, catalog: str):
    """Create the catalog if needed.

    On workspaces with Default Storage, ``CREATE CATALOG`` needs a managed location. In that
    case, reuse the storage bucket of an existing catalog with a unique prefix.
    """
    try:  # an existing catalog needs no CREATE CATALOG privilege
        spark.sql(f"DESCRIBE CATALOG `{catalog}`")
        return
    except Exception:
        pass
    try:
        spark.sql(f"CREATE CATALOG IF NOT EXISTS `{catalog}`")
        return
    except Exception as e:
        if "storage root URL does not exist" not in str(e) and "Default Storage" not in str(e):
            raise
        error = e
    cat_df = spark.sql("SHOW CATALOGS")
    cat_col = cat_df.columns[0]
    for row in cat_df.collect():
        name = row[cat_col]
        if name in ("system", "samples", catalog):
            continue
        try:
            info = {r[0]: r[1] for r in spark.sql(f"DESCRIBE CATALOG EXTENDED `{name}`").collect()}
        except Exception:
            continue
        location = info.get("Storage Root", "") or info.get("Storage Location", "")
        if location.startswith(("s3://", "abfss://", "gs://")):
            scheme, rest = location.split("://", 1)
            bucket = f"{scheme}://{rest.split('/')[0]}"
            spark.sql(f"CREATE CATALOG IF NOT EXISTS `{catalog}` MANAGED LOCATION '{bucket}/solacc/{catalog}'")
            return
    raise ValueError(
        f"Could not create catalog {catalog}: specify an existing catalog in the widget, "
        "or create the catalog with a MANAGED LOCATION."
    ) from error


# ---------------------------------------------------------------- images
def chair_tokens(images_dir: str = config.IMAGES_DIR) -> list[str]:
    """The unique tokens: one sub-folder of training photos per chair."""
    return sorted(d for d in os.listdir(images_dir) if os.path.isdir(os.path.join(images_dir, d)))


def load_image(path: str) -> Image.Image:
    """Open a photo upright (applies the EXIF orientation, if any) as RGB."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def square_resize(img: Image.Image, size: int = config.IMAGE_SIZE) -> Image.Image:
    """Center-crop to a square and resize to the training resolution."""
    return ImageOps.fit(img, (size, size), method=Image.Resampling.LANCZOS)


def image_to_base64(img: Image.Image, fmt: str = "PNG", **save_kwargs) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def base64_to_image(data: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def image_grid(images: list[Image.Image], cols: int, cell: int = 256) -> Image.Image:
    """Tile images into one picture for display."""
    rows = (len(images) + cols - 1) // cols
    grid = Image.new("RGB", (cols * cell, rows * cell), "white")
    for i, img in enumerate(images):
        grid.paste(img.resize((cell, cell)), ((i % cols) * cell, (i // cols) * cell))
    return grid


# ---------------------------------------------------------------- captions
# DreamBooth captions describe what changes from photo to photo, never the subject itself:
# the subject's look must be learned by its token. If the caption described the chair
# ("black tufted leather lounge chair"), the model would learn the chair from those words and
# the token would carry almost nothing.
CAPTION_INSTRUCTIONS = (
    "This photo is used to fine-tune an image generation model on the chair in it. In at most 20 words, "
    "describe only the camera viewpoint, the background, the floor and the lighting. Do NOT describe the "
    "chair itself (no color, material, shape or style of the chair) and do not name any brand or designer. "
    "Start with a lowercase word, for example: 'seen from a high front angle on a light wood floor in a bright showroom'."
)


def caption_prefix(token: str, theme: str = config.THEME) -> str:
    """The unique token goes into every caption, so the model associates it with the subject."""
    return f"a photo of a {token} {theme}"


def caption_image(w, img: Image.Image, token: str, endpoint: str = config.CAPTION_ENDPOINT) -> str:
    """Caption a training photo with a vision model on the Foundation Model API."""
    small = img.copy()
    small.thumbnail((768, 768))
    body = {
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": CAPTION_INSTRUCTIONS},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_to_base64(small, 'JPEG', quality=85)}"}},
        ]}],
        "max_tokens": 120,
    }
    response = w.api_client.do("POST", f"/serving-endpoints/{endpoint}/invocations", body=body)
    description = response["choices"][0]["message"]["content"].strip().rstrip(".")
    return f"{caption_prefix(token)}, {description}"


def write_dataset(records: Iterable[tuple[Image.Image, str]], dataset_dir: str) -> int:
    """Write images and captions in the Hugging Face ``imagefolder`` layout.

    ``load_dataset(dataset_dir)`` (used by the training script's ``--dataset_name``) then
    returns a ``train`` split with ``image`` and ``caption`` columns.
    """
    train_dir = os.path.join(dataset_dir, "train")
    os.makedirs(train_dir, exist_ok=True)
    for name in os.listdir(train_dir):  # start from an empty folder
        os.remove(os.path.join(train_dir, name))
    count = 0
    with open(os.path.join(train_dir, "metadata.jsonl"), "w") as meta:
        for i, (img, caption) in enumerate(records):
            file_name = f"{i:04d}.jpg"
            img.save(os.path.join(train_dir, file_name), quality=95)
            meta.write(json.dumps({"file_name": file_name, "caption": caption}) + "\n")
            count += 1
    return count


# ---------------------------------------------------------------- training job
def submit_gpu_notebook_run(w, notebook_path: str, parameters: dict, run_name: str,
                            accelerator: str = "GPU_1xH100", base_environment: str = "databricks_ai_v6") -> int:
    """Run a notebook as a one-time job on serverless GPU compute and return the run ID.

    Uses the Jobs API directly because the task-level ``compute.hardware_accelerator`` field
    may be missing from older SDK versions.
    """
    body = {
        "run_name": run_name,
        "tasks": [{
            "task_key": "train",
            "notebook_task": {"notebook_path": notebook_path, "base_parameters": {k: str(v) for k, v in parameters.items()}},
            "environment_key": "ai",
            "compute": {"hardware_accelerator": accelerator},
        }],
        "environments": [{"environment_key": "ai", "spec": {"base_environment": base_environment}}],
    }
    return w.api_client.do("POST", "/api/2.2/jobs/runs/submit", body=body)["run_id"]


def wait_for_run(w, run_id: int, poll_seconds: int = 30, timeout_minutes: int = 180, log=print) -> dict:
    """Wait for a job run to finish; raise if it did not succeed."""
    deadline = time.time() + timeout_minutes * 60
    last_state: Optional[str] = None
    while time.time() < deadline:
        run = w.api_client.do("GET", "/api/2.2/jobs/runs/get", query={"run_id": run_id})
        state = run["state"]
        current = state.get("result_state") or state["life_cycle_state"]
        if current != last_state:
            log(f"Training run {run_id}: {current}")
            last_state = current
        if state["life_cycle_state"] in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
            if state.get("result_state") != "SUCCESS":
                raise RuntimeError(f"Training run failed ({current}): {state.get('state_message', '')} {run.get('run_page_url', '')}")
            return run
        time.sleep(poll_seconds)
    raise TimeoutError(f"Training run {run_id} did not finish within {timeout_minutes} minutes")

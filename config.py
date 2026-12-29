"""Shared settings for the personalized image generation notebooks, the training job and the app."""
import os

# Base model: FLUX.2 [klein] Base 4B (Apache 2.0, not gated). The undistilled base model is the
# variant Black Forest Labs recommends for LoRA fine-tuning.
BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-4B"

# Hosted vision model that writes the training captions (Databricks Foundation Model API)
CAPTION_ENDPOINT = os.getenv("PIG_CAPTION_ENDPOINT", "databricks-claude-sonnet-5-5")

# Generation defaults recommended for the base model (50 steps, guidance 4.0). Fewer steps are faster.
DEFAULT_STEPS = 28
DEFAULT_GUIDANCE = 4.0
IMAGE_SIZE = 1024

# The training images: one folder per chair, named after the chair's unique token
THEME = "chair"
IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images", THEME)


class Config:
    """Unity Catalog locations derived from a catalog and a schema."""

    def __init__(self, catalog: str = None, schema: str = None):
        self.catalog = catalog or os.getenv("PIG_CATALOG", "personalized_image_gen")
        self.schema = schema or os.getenv("PIG_SCHEMA", THEME)

    @property
    def volume_root(self) -> str:
        return f"/Volumes/{self.catalog}/{self.schema}"

    @property
    def raw_images_dir(self) -> str:
        """Original photos, one sub-folder per chair token."""
        return f"{self.volume_root}/images"

    @property
    def dataset_dir(self) -> str:
        """Training set: resized images + metadata.jsonl with captions (Hugging Face imagefolder layout)."""
        return f"{self.volume_root}/dataset"

    @property
    def adapter_dir(self) -> str:
        """LoRA weights written by the training job."""
        return f"{self.volume_root}/adapter"

    @property
    def registered_model_name(self) -> str:
        return f"{self.catalog}.{self.schema}.flux2_klein_{THEME}_lora"

    @property
    def endpoint_name(self) -> str:
        return os.getenv("PIG_ENDPOINT_NAME", f"flux2-klein-{THEME}")

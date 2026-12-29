"""MLflow model: FLUX.2 [klein] with one fine-tuned LoRA adapter per subject.

Input: a DataFrame with ``prompt`` and optional ``num_inference_steps``, ``guidance_scale``
and ``seed`` columns. The adapter is chosen by the subject token in the prompt (for example
``bcnchr``); a prompt without a token uses the base model.
Output: one base64-encoded PNG per row (column ``image``) and the adapter used (``adapter``).
Returning PNGs keeps responses small (a raw 1024x1024 RGB array is ~3 million numbers in JSON).
"""
import base64
import io
import os
import re
from typing import Optional

import mlflow
import pandas as pd

LORA_WEIGHT_NAME = "pytorch_lora_weights.safetensors"


def find_adapters(adapter_root: str) -> list[str]:
    """Subject tokens with trained weights: ``<adapter_root>/<token>/pytorch_lora_weights.safetensors``."""
    return sorted(
        name for name in os.listdir(adapter_root)
        if os.path.isfile(os.path.join(adapter_root, name, LORA_WEIGHT_NAME))
    )


def adapter_for_prompt(prompt: str, adapters: list[str]) -> Optional[str]:
    """The first subject token that appears as a word in the prompt, if any."""
    words = set(re.findall(r"[a-z0-9_]+", prompt.lower()))
    return next((token for token in adapters if token.lower() in words), None)


class PersonalizedImageModel(mlflow.pyfunc.PythonModel):
    def __init__(self, base_model: str, default_steps: int = 28, default_guidance: float = 4.0, size: int = 1024):
        self.base_model = base_model
        self.default_steps = default_steps
        self.default_guidance = default_guidance
        self.size = size

    def load_context(self, context):
        import torch
        from diffusers import Flux2KleinPipeline

        self.torch = torch
        self.pipe = Flux2KleinPipeline.from_pretrained(self.base_model, dtype=torch.bfloat16)
        root = context.artifacts["lora"]
        self.adapters = find_adapters(root)
        for token in self.adapters:
            self.pipe.load_lora_weights(os.path.join(root, token), weight_name=LORA_WEIGHT_NAME, adapter_name=token)
        if torch.cuda.is_available():
            # The base model needs ~17 GB in bfloat16. Keep it on the GPU when it fits comfortably,
            # otherwise (24 GB GPUs) move idle components to CPU memory.
            if torch.cuda.get_device_properties(0).total_memory > 40 * 2**30:
                self.pipe.to("cuda")
            else:
                self.pipe.enable_model_cpu_offload()

    def _value(self, row, column, default, cast):
        value = row.get(column)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        return cast(value)

    def _activate(self, adapter: Optional[str]):
        if adapter is None:
            self.pipe.disable_lora()
        else:
            self.pipe.enable_lora()
            self.pipe.set_adapters([adapter])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        images, used = [], []
        for row in model_input.to_dict(orient="records"):
            prompt = str(row["prompt"])
            adapter = adapter_for_prompt(prompt, self.adapters)
            self._activate(adapter)
            seed = self._value(row, "seed", None, int)
            generator = self.torch.Generator("cpu").manual_seed(seed) if seed is not None else None
            image = self.pipe(
                prompt=prompt,
                num_inference_steps=self._value(row, "num_inference_steps", self.default_steps, int),
                guidance_scale=self._value(row, "guidance_scale", self.default_guidance, float),
                height=self.size,
                width=self.size,
                generator=generator,
            ).images[0]
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
            used.append(adapter or "")
        return pd.DataFrame({"image": images, "adapter": used})

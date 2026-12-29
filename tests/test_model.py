import os
import types

import pandas as pd
from PIL import Image

import utils
from model import LORA_WEIGHT_NAME, PersonalizedImageModel, adapter_for_prompt, find_adapters


class FakePipe:
    def __init__(self):
        self.calls = []
        self.active = None

    def disable_lora(self):
        self.active = None

    def enable_lora(self):
        pass

    def set_adapters(self, names):
        self.active = names[0]

    def __call__(self, **kwargs):
        self.calls.append({**kwargs, "adapter": self.active})
        return types.SimpleNamespace(images=[Image.new("RGB", (4, 4), (0, 128, 0))])


class FakeGenerator:
    def __init__(self, device):
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


def make_model():
    model = PersonalizedImageModel("base", default_steps=28, default_guidance=4.0, size=1024)
    model.pipe = FakePipe()
    model.torch = types.SimpleNamespace(Generator=FakeGenerator)
    model.adapters = ["bcnchr", "rckchr"]
    return model


def test_find_adapters_lists_folders_with_weights(tmp_path):
    for token in ["bcnchr", "rckchr"]:
        (tmp_path / token).mkdir()
        (tmp_path / token / LORA_WEIGHT_NAME).write_bytes(b"x")
    (tmp_path / "empty").mkdir()
    (tmp_path / "README.md").write_text("not an adapter")
    assert find_adapters(str(tmp_path)) == ["bcnchr", "rckchr"]


def test_adapter_is_chosen_by_the_token_in_the_prompt():
    adapters = ["bcnchr", "rckchr"]
    assert adapter_for_prompt("A photo of a red RCKCHR chair, on a beach", adapters) == "rckchr"
    assert adapter_for_prompt("a photo of a chair", adapters) is None
    assert adapter_for_prompt("a photo of a bcnchrx chair", adapters) is None  # whole words only


def test_predict_returns_one_png_per_prompt_and_applies_defaults():
    model = make_model()
    out = model.predict(None, pd.DataFrame({
        "prompt": ["a bcnchr chair", "a chair"], "num_inference_steps": [10, None], "seed": [3, None]}))
    assert list(out.columns) == ["image", "adapter"] and len(out) == 2
    assert list(out["adapter"]) == ["bcnchr", ""]
    assert utils.base64_to_image(out["image"][0]).getpixel((0, 0)) == (0, 128, 0)
    first, second = model.pipe.calls
    assert first["adapter"] == "bcnchr" and second["adapter"] is None
    assert first["num_inference_steps"] == 10 and first["generator"].seed == 3
    assert second["num_inference_steps"] == 28 and second["generator"] is None
    assert first["guidance_scale"] == 4.0 and first["height"] == first["width"] == 1024

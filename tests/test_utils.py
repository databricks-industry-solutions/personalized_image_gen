import json
import os

import pytest
from PIL import Image

import config
import utils


class FakeApiClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def do(self, method, path, body=None, query=None):
        self.calls.append((method, path, body, query))
        return self.responses.pop(0)


class FakeWorkspace:
    def __init__(self, responses):
        self.api_client = FakeApiClient(responses)


def test_config_locations():
    cfg = config.Config("cat", "sch")
    assert cfg.dataset_dir == "/Volumes/cat/sch/dataset"
    assert cfg.adapter_dir == "/Volumes/cat/sch/adapter"
    assert cfg.registered_model_name == "cat.sch.flux2_klein_chair_lora"


def test_chair_tokens_are_the_image_folders():
    assert utils.chair_tokens() == ["bcnchr", "emslng", "hsmnchr", "rckchr", "wdnchr"]


def test_photos_load_upright_and_resize_to_squares():
    path = os.path.join(config.IMAGES_DIR, "bcnchr", sorted(os.listdir(os.path.join(config.IMAGES_DIR, "bcnchr")))[0])
    img = utils.load_image(path)
    assert img.mode == "RGB"
    assert utils.square_resize(img, 64).size == (64, 64)
    wide = Image.new("RGB", (300, 100))
    assert utils.square_resize(wide, 50).size == (50, 50)


def test_base64_round_trip():
    img = Image.new("RGB", (8, 8), (255, 0, 0))
    back = utils.base64_to_image(utils.image_to_base64(img))
    assert back.size == (8, 8) and back.getpixel((0, 0)) == (255, 0, 0)


def test_image_grid_size():
    grid = utils.image_grid([Image.new("RGB", (10, 10))] * 7, cols=3, cell=20)
    assert grid.size == (60, 60)


def test_caption_contains_the_token_and_the_description():
    w = FakeWorkspace([{"choices": [{"message": {"content": "black leather seat in a bright showroom."}}]}])
    caption = utils.caption_image(w, Image.new("RGB", (2000, 1000)), "bcnchr", endpoint="vision")
    assert caption == "a photo of a bcnchr chair, black leather seat in a bright showroom"
    method, path, body, _ = w.api_client.calls[0]
    assert (method, path) == ("POST", "/serving-endpoints/vision/invocations")
    image_part = body["messages"][0]["content"][1]
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_write_dataset_uses_the_imagefolder_layout(tmp_path):
    records = [(Image.new("RGB", (16, 16)), f"caption {i}") for i in range(3)]
    assert utils.write_dataset(records, str(tmp_path)) == 3
    lines = [json.loads(l) for l in open(tmp_path / "train" / "metadata.jsonl")]
    assert lines[1] == {"file_name": "0001.jpg", "caption": "caption 1"}
    assert all((tmp_path / "train" / l["file_name"]).exists() for l in lines)
    # Writing again replaces the previous training set
    assert utils.write_dataset(records[:1], str(tmp_path)) == 1
    assert sorted(os.listdir(tmp_path / "train")) == ["0000.jpg", "metadata.jsonl"]


def test_submit_gpu_run_requests_the_accelerator():
    w = FakeWorkspace([{"run_id": 42}])
    assert utils.submit_gpu_notebook_run(w, "/Users/me/03a_train_lora", {"max_train_steps": 10}, "train") == 42
    _, path, body, _ = w.api_client.calls[0]
    assert path == "/api/2.2/jobs/runs/submit"
    task = body["tasks"][0]
    assert task["compute"] == {"hardware_accelerator": "GPU_1xH100"}
    assert task["notebook_task"]["base_parameters"] == {"max_train_steps": "10"}
    assert body["environments"][0]["spec"] == {"base_environment": "databricks_ai_v6"}


def test_wait_for_run(monkeypatch):
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)
    running = {"state": {"life_cycle_state": "RUNNING"}}
    ok = {"state": {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"}}
    failed = {"state": {"life_cycle_state": "TERMINATED", "result_state": "FAILED", "state_message": "boom"}}
    assert utils.wait_for_run(FakeWorkspace([running, ok]), 1, log=lambda m: None) == ok
    with pytest.raises(RuntimeError, match="boom"):
        utils.wait_for_run(FakeWorkspace([failed]), 1, log=lambda m: None)

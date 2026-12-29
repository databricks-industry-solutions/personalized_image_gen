# Personalized Image Generation – How to Run

## Prerequisites

- A Databricks workspace with Unity Catalog, **serverless compute**, **serverless GPU compute** (AI Runtime: A10 and H100), GPU Model Serving, the Foundation Model API and Databricks Apps.
- The Foundation Model endpoint `databricks-claude-sonnet-5-5` for the image captions (change `CAPTION_ENDPOINT` in `config.py` to use another vision model).
- Internet access from serverless compute and Model Serving to Hugging Face, to download [FLUX.2 [klein] Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B). The model is not gated, so no Hugging Face token is needed.
- Permission to create a schema (and optionally a catalog), a Model Serving endpoint and a Databricks App.

No clusters, access tokens or secrets are needed. The notebooks and the app use Databricks' default authentication (your identity in notebooks, the app's service principal in the app).

## Run the notebooks

1. Clone this repository into a Databricks [Git folder](https://docs.databricks.com/aws/en/repos/).
2. Run the notebooks in order:

| Notebook | Compute | Creates |
|----------|---------|---------|
| `01_introduction` | Serverless GPU, 1xA10 | – (an image from the base model) |
| `02_data_prep` | Serverless | Volumes `images` (the photos), `dataset` (per chair: cropped images + `metadata.jsonl` with Claude captions) and `adapter` |
| `03_fine_tuning` | Serverless GPU, 1xA10 | A one-time serverless **1xH100** job that runs `03a_train_lora`; one LoRA adapter per chair in the `adapter` volume (`adapter/<token>`); the registered model `<catalog>.<schema>.flux2_klein_chair_lora` (alias `champion`); an MLflow experiment with the training metrics |
| `04_deploy_model` | Serverless | GPU Model Serving endpoint `flux2-klein-chair` (scale to zero) |
| `05_deploy_app` | Serverless | Databricks App `personalized-image-gen` |

For serverless GPU, select **Serverless GPU → 1xA10** in the compute drop-down; the Databricks AI environment (with PyTorch) is selected automatically. Training the five adapters on the H100 takes roughly 30 minutes (500 steps per chair), plus a few minutes to start the GPU and download the model. Creating the Model Serving endpoint takes 20–40 minutes. On the endpoint (A10G on AWS), one 1024 × 1024 image with 28 steps takes about a minute.

### Widgets

| Widget | Default | Notebooks |
|--------|---------|-----------|
| `catalog` | `personalized_image_gen` | `02`–`04` |
| `schema` | `chair` | `02`–`04` |
| `max_train_steps` | `500` (per chair) | `03` |
| `experiment_name` | `personalized_image_gen` (in your home folder) | `03` |
| `endpoint_name` | `flux2-klein-chair` | `04`, `05` |
| `app_name` | `personalized-image-gen` | `05` |

If you can't create catalogs, set `catalog` to an existing catalog where you can create schemas.

### Your own images

Replace the folders in `images/chair/` with one folder of photos per subject, named after a unique token (a short made-up word such as `bcnchr`). Five photos per subject are enough; each subject gets its own adapter. Update the `CHAIRS` list in `app/app.py` to show your tokens in the app.

Why one adapter per subject: FLUX.2 [klein] reads prompts with a large language model (Qwen) that splits made-up tokens into common word pieces (`bcnchr` → `bc·n·chr`), so the tokens of different subjects look almost the same to the model. A single adapter trained on all subjects blends them together. The served model loads all adapters and uses the one whose token appears in the prompt; a prompt without a token uses the base model.

## The app

`05_deploy_app` creates a Databricks App with `CAN_QUERY` permission on the endpoint and deploys the `app/` folder. Pick a chair, write a prompt containing the chair's token and generate an image; remove the token to compare with the base model. With *scale to zero*, the first request after an idle period waits several minutes while the endpoint starts.

To run the app locally: `cd app && uv sync`, set `DATABRICKS_CONFIG_PROFILE` and `PIG_ENDPOINT_NAME`, then `uv run streamlit run app.py`.

## Run everything as one job (optional)

The repository includes a [Declarative Automation Bundle](https://docs.databricks.com/aws/en/dev-tools/bundles/) with a serverless job that runs all notebooks, deploys the endpoint and the app:

```bash
databricks bundle deploy --profile <profile> --var catalog=<catalog>
databricks bundle run personalized_image_gen --profile <profile>
```

Other variables: `schema`, `experiment_name`, `max_train_steps`, `endpoint_name`, `app_name`.

## Dependencies

- **Notebooks:** the GPU notebooks use the Databricks AI environment (PyTorch, transformers, peft, accelerate, datasets) and install only `diffusers` with `%pip`. `huggingface-hub` is kept below 2.0 because the preinstalled transformers 5.x requires it.
- **Training script:** `personalized_image_generation/train_dreambooth_lora_flux2_klein.py` is the Diffusers v0.43.0 example script (Apache 2.0), unchanged. Keep `diffusers` on 0.43.x, or replace the script with the version from the matching Diffusers release.
- **Model Serving:** the model's requirements pin the versions used in the notebook.
- **App:** `app/pyproject.toml` lists the direct dependencies; `app/uv.lock` pins the full set, which Databricks Apps installs. Change dependencies in `pyproject.toml` and run `uv lock`. `uv.lock` must reference public PyPI (`https://pypi.org/simple`).

## Offline tests

```bash
uv run --with pytest --with pillow --with pandas --with mlflow-skinny pytest tests
```

The tests cover the helpers (captions, training-set layout, the training job request) and the MLflow model wrapper with a stand-in pipeline; no workspace or GPU is needed.

## Clean up

Delete the app (**Apps** page) and the Model Serving endpoint (**Serving** page) to stop paying for them, then the schema: `DROP SCHEMA <catalog>.<schema> CASCADE`.

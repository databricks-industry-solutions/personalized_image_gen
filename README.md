<img src=https://raw.githubusercontent.com/databricks-industry-solutions/.github/main/profile/solacc_logo.png width="600px">

[![SERVERLESS](https://img.shields.io/badge/COMPUTE-SERVERLESS_GPU-red?logo=databricks&style=for-the-badge)](https://docs.databricks.com/aws/en/machine-learning/ai-runtime)
[![CLOUD](https://img.shields.io/badge/CLOUD-AWS_|_AZURE-blue?logo=googlecloud&style=for-the-badge)](https://databricks.com/try-databricks)
[![POC](https://img.shields.io/badge/POC-4_hours-green?style=for-the-badge)](https://databricks.com/try-databricks)

## Business Problem
Recent advancements in large text-to-image models have shown unparalleled capabilities, enabling high-quality generation of images in diverse contexts based on natural language prompts or existing images. Today, design professionals across various industries are harnessing these models to generate images that serve as inspiration for their next product designs. With or without further refinement, the generated images may even be used as initial prototypes.

Like any other generative models, tailoring the output content is crucial for building a successful application. For example, fashion designers may want to generate images of an item reflecting the style of a specific collection. Furniture designers may want to see famous designer chairs made from different materials. Customization is necessary for such use cases. However, pre-trained text-to-image models available today often lack the capacity to accurately generate specific subjects in various contexts. Thus, fine-tuning the models on the  specific subject images becomes essential.

This solution accelerator provides users with a tool to expedite the end-to-end development of personalized image generation models. The asset including a series of notebooks demonstrates how to preprocess subject images, how to fine-tune a text-to-image diffusion model, how to manage the fine-tuned model, and how to make that model available for downstream applications by deploying it behind a real-time endpoint. The solution is by design customizable (bring your own images) and scalable leveraging the powerful distributed compute infrastructure of Databricks.

The solution uses DreamBooth to fine-tune FLUX.2 [klein] using sample images featuring designer chairs.


## Why FLUX.2 [klein]?
[FLUX.2 [klein] Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) is a recent open text-to-image model by Black Forest Labs. It is released under the **Apache 2.0** license, so it can be used commercially, and its weights are on Hugging Face without an access request. At 4 billion parameters it produces much better images than earlier open models such as Stable Diffusion XL while still fitting on a single 24 GB GPU for inference. We use the undistilled *base* variant, which Black Forest Labs recommends for fine-tuning and LoRA training.


## Why DreamBooth?
[Dreambooth](https://dreambooth.github.io/) is an innovative technique developed by researchers from Google Research and Boston University that enables fine-tuning of text-to-image models using only a few images depicting a particular subject or style. Through fine-tuning the models acquire the ability to generate images of the subject/s in diverse contexts. DreamBooth is integrated into Hugging Face's Diffusers library, which provides a DreamBooth LoRA training script for FLUX.2 [klein].


## Why Databricks Mosaic AI?
[Databricks Mosaic AI](https://www.databricks.com/product/machine-learning) offers a great option for GenAI project development and management. It provides a scalable unified platform scoping Data and AI. Data needed to train models is readily available via [Unity Catalog Volumes](https://www.databricks.com/product/unity-catalog) and GenAI models can be easily managed and deployed using [MLflow](https://www.databricks.com/product/managed-mlflow).


## Getting Started
Clone this repository into a Databricks [Git folder](https://docs.databricks.com/aws/en/repos/) and run the notebooks in order. Everything runs on **serverless compute**; no clusters are needed. See [RUNME.md](RUNME.md) for details.

| Notebook | Compute | What it does |
|----------|---------|--------------|
| [01_introduction](01_introduction.ipynb) | Serverless GPU (A10) | Downloads FLUX.2 [klein] from Hugging Face and generates an image from a simple prompt |
| [02_data_prep](02_data_prep.ipynb) | Serverless | Copies 25 photos of five designer chairs into a Unity Catalog Volume and captions them with Claude through the Foundation Model API; each caption contains the chair's unique token |
| [03_fine_tuning](03_fine_tuning.ipynb) | Serverless GPU (A10) | Trains one DreamBooth LoRA adapter per chair as a serverless **H100** job ([03a_train_lora](03a_train_lora.ipynb)), tries the fine-tuned model, and registers it in Unity Catalog with MLflow |
| [04_deploy_model](04_deploy_model.ipynb) | Serverless | Deploys the model behind a GPU Model Serving endpoint and generates an image through its REST API |
| [05_deploy_app](05_deploy_app.ipynb) | Serverless | Deploys a Databricks App (Streamlit) where users pick a chair, write a prompt and get an image |

To use your own images, replace the folders in `images/chair/` (one folder of photos per subject, named after its token).

Note that DreamBooth is sensitive to hyperparameters, and it is known to easily overfit. For a detailed explanation of the limitations and how to deal with them, read the original [paper](https://arxiv.org/abs/2208.12242) or this [blog post](https://huggingface.co/blog/dreambooth).

## Reference Architecture
<img src='images/architecture/architecture.png' width=900>

## Authors
<ryuta.yoshimatsu@databricks.com>

## Project support 

Please note the code in this project is provided for your exploration only, and are not formally supported by Databricks with Service Level Agreements (SLAs). They are provided AS-IS and we do not make any guarantees of any kind. Please do not submit a support ticket relating to any issues arising from the use of these projects. The source in this project is provided subject to the Databricks [License](./LICENSE.md). All included or referenced third party libraries are subject to the licenses set forth below.

Any issues discovered through the use of this project should be filed as GitHub Issues on the Repo. They will be reviewed as time permits, but there are no formal SLAs for support. 

## License

&copy; 2026 Databricks, Inc. All rights reserved. The source in this notebook is provided subject to the Databricks License [https://databricks.com/db-license-source].  All included or referenced third party libraries are subject to the licenses set forth below.

| library | description | license | source |
|---------|-------------|---------|--------|
| diffusers | A library for pretrained diffusion models for generating images, audio, etc. | Apache 2.0 | https://pypi.org/project/diffusers/ |
| FLUX.2 [klein] Base 4B | A text-to-image model by Black Forest Labs | Apache 2.0 | https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B |
| peft | Parameter-efficient fine-tuning methods such as LoRA | Apache 2.0 | https://pypi.org/project/peft/ |
| accelerate | Training on any device and distributed configuration | Apache 2.0 | https://pypi.org/project/accelerate/ |
| streamlit | A framework for data apps | Apache 2.0 | https://pypi.org/project/streamlit/ |

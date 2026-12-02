
# Shelf-Defense

## Team

Team name: Shelf-Defense

Team members:
- Member 1: Mark Ijeoma Precious
- Member 2: Awal Salamatu Junior
- Member 3: Kamanu Prosper Ugonna

## Communication

Our team will communicate using WhatsApp and Voov

## Project direction

We want to help supermarket and retail store staff use shelf images to identify products that may be running low or out of stock so they can make faster restocking decisions.

## Lab 02 — Build a Repeatable Baseline

### Project Objective

Shelf-Defense aims to help supermarket and retail store staff identify empty or low-stock shelf areas using computer vision. The goal of Lab 02 is to create a simple, repeatable AI baseline that processes shelf images, evaluates its performance, and saves a measured result.

### Dataset

The project uses the **Retail Shelf Object Detection** dataset obtained from Roboflow Universe.

The dataset contains retail shelf images with annotations for two classes: `object` and `empty`.

The baseline selects 40 images for training and 12 images for validation.

For dataset source, placement, and preparation instructions, see `data/README.md`.

### Python Environment

- Python version: 3.11.17
- Operating system used: macOS
- Model: YOLOv8n
- Framework: Ultralytics YOLO

### Installation

From the project root, create and activate a virtual environment:

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

### Running the Baseline

Ensure the dataset is placed in `data/retail_shelf/` following the instructions in `data/README.md`.

Run the baseline from the repository root:

```bash
python src/baseline_pipeline.py
```

The pipeline automatically loads the images and annotations, checks the required input files, creates a reproducible sample, fine-tunes the pretrained model, evaluates it, and saves the result to:

`reports/baseline_metrics.json`

### Baseline Experiment

- **Experiment:** shelf_defense_baseline_v1
- **Model:** Pretrained YOLOv8n fine-tuned for 2 epochs
- **Training sample:** 40 selected images, 37 usable
- **Evaluation sample:** 12 selected images, 9 usable
- **Random seed:** 42
- **Primary metric:** mAP@50
- **Measured result:** 0.0114

### Limitation

The experiment used a small dataset and only two training epochs. Three training images and three validation images were excluded because their annotations mixed object-detection and segmentation formats.

The small evaluation sample may not represent different lighting conditions, camera angles, shelf arrangements, and products found in real supermarkets.

This baseline is an initial measured result, not evidence that the system is ready for real-world deployment.

### Reproducibility

The pipeline uses a fixed random seed and documented dataset locations. Another team member must independently clone the repository, follow the setup and data instructions, execute the baseline, and confirm that `reports/baseline_metrics.json` is generated.

## Lab 04 — Inference Demo

### Inference workflow

The inference demo reuses the trained YOLOv8n model from Lab 02. A staff member submits a shelf image, the system checks the input, processes the image, and produces detections for staff review.

The system uses a decision rule to send uncertain results for manual checking. If inference is unavailable, the safe action is manual shelf inspection.

### Running the Inference Demo

Activate the Python 3.11 environment and run the following command from the project root:

```bash
source .venv311/bin/activate
python src/inference_demo.py --input-ref data/retail_shelf/valid/images/train_884_jpg.rf.8f7ce5bfdae5ae80f185d44b6aed6b33.jpg
```

The demo saves two example inference records to:

`reports/inference_demo.jsonl`

The records demonstrate a normal model response and a controlled unavailable response.

### Architecture

See `docs/inference_architecture.drawio` for the editable inference architecture diagram.

## Lab 05 — Input Validation and Assurance

### Input Contract

The project uses `config/input_contract.json` to define the requirements for shelf images before model inference.

The input contract checks:

- Required request fields.
- Allowed image formats: JPG, JPEG, and PNG.
- Minimum image dimensions of 320 × 320 pixels.
- Approved image sources: `shelf_camera` and `staff_upload`.
- Matching preprocessing identity.
- Images below 640 × 640 pixels are routed for staff review.

### Validation Workflow

The validation logic is implemented in `src/input_validation.py`.

The system uses three validation outcomes:

- `pass`: input meets all requirements and can proceed to prediction.
- `warning`: input requires staff review and prediction is not called.
- `error`: input is rejected before prediction.

Automated tests are available in `tests/test_input_validation.py`.

## Lab 06 — Cloud Deployment

### Deployment Environment

The Shelf-Defense inference API was deployed to an Ubuntu 24.04 virtual machine on Yandex Cloud.

- Operating system: Ubuntu 24.04 LTS
- CPU: 2 vCPUs
- Memory: 4 GB RAM
- API framework: FastAPI
- Model: YOLOv8n trained in Lab 02
- Inference device: CPU

The cloud API source code is stored in `cloud/shelf_defense_app.py`.

### API Endpoints

The deployed service provides the following endpoints:

- `GET /shelf-defense/health` — checks whether the Shelf-Defense service is running and identifies the model.
- `POST /shelf-defense/predict` — accepts an uploaded shelf image and validates it before model inference.

The interactive API documentation is available at `/docs` on the deployed service.

### Input Validation and Prediction

The API checks the uploaded image format, dimensions, approved source, and preprocessing identity before calling the trained model.

Invalid inputs are rejected. Inputs that require review are routed for staff inspection without running prediction.

Valid inputs are passed to the YOLOv8n model. The API records the validation results, prediction outcome, model version, and processing time in JSONL format.

### Cloud Test Results

Three cloud API tests were completed:

1. **Low-resolution image:** A 447 × 447 image passed the minimum dimension check but received a warning because it was below the 640 × 640 review threshold. Prediction was not called.
2. **Valid image:** A 1920 × 1080 JPEG from `staff_upload` passed validation. The model ran successfully in approximately 1,448 ms. It returned zero detections, so the result was marked for staff review.
3. **Invalid source:** An image submitted with `unknown_source` was rejected. Prediction was not called.

### Cloud Evidence

The cloud service saves request records in:

`reports/shelf_defense_predictions.jsonl`

The records include request IDs, validation results, selected actions, prediction status, model version, preprocessing identity, and latency.

The cloud deployment demonstrates that input validation takes place before inference, that the trained model can run on a cloud VM, and that requests are recorded for review.

### Limitations

The cloud test demonstrates successful deployment and model execution, but it does not establish reliable real-world shelf detection. The valid test image produced zero detections.

Staff review remains necessary when the model produces no detections or uncertain results.

The cloud VM is a learning deployment and should not be treated as a production-ready retail system.

### Security

Private SSH keys, environment files, credentials, model weights, and private dataset images are not included in the GitHub repository.
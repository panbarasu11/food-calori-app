# PlateScale AI — Food Recognition and Calorie Estimation Using Deep Learning

An end-to-end ML + full-stack web application that identifies plated food from photos, automatically estimates portion weight in grams via segmentation + monocular depth + reference-object scale calibration + Nutrition5k learned correction, and calculates calories and macronutrients with a daily tracking dashboard.

---

## Project Structure

```text
food-calorie-app/
├── data/                         # Local food datasets; keep downloaded source images out of source control
├── nutrition/
│   ├── nutrition_per_100g.csv    # Nutrient values per 100g by food class
│   └── food_density.csv          # Approximate bulk density (g/cm³) with cited sources
├── model/                        # Classifier, optional fine-tuned CLIP/UEC checkpoints, portion model & reports
├── src/
│   ├── config.py                 # Environment-driven configuration
│   ├── data_utils.py             # Food-101 download & official train/val/test split loader
│   ├── external_datasets.py      # Resumable downloads, label merging, deduplication & split manifest
│   ├── prepare_external_datasets.py # Download and prepare the requested external datasets
│   ├── train_classifier.py       # Two-stage EfficientNetB0 transfer learning + fine-tuning
│   ├── train_merged_food_classifier.py # Fine-tune CLIP and compare against the deployed model
│   ├── train_uec_segmenter.py    # Separate semantic-segmentation training/evaluation
│   ├── uec_segmentation.py       # UEC mask decoding and DeepLabV3 helpers
│   ├── evaluate_classifier.py    # Top-1 / Top-5 test evaluation, confusion matrix & report
│   ├── predict.py                # Local CLIP zero-shot food matching + EfficientNet features
│   ├── segment.py                # YOLOv8-seg (optional SAM) + GrabCut fallback food masks
│   ├── depth.py                  # Depth Anything V2 / MiDaS relative height map
│   ├── calibrate.py              # Coin / credit card / dinner plate px-per-cm calibration
│   ├── portion.py                # Unified geometric + learned portion & nutrition pipeline
│   ├── train_portion.py          # Nutrition5k overhead dataset loader & regression head trainer
│   ├── evaluate_portion.py       # Nutrition5k held-out & self-collected weighed-meal evaluator
│   ├── nutrition.py              # Nutrition CSV lookup & gram-scaling calculations
│   └── db.py                     # SQLite history, daily totals & 7-day trend helpers
├── app.py                        # Flask REST API + web app
├── app_streamlit.py              # Streamlit prototype reusing src/ inference
├── templates/index.html          # Responsive Navy & Coral frontend
├── static/css/style.css
├── static/js/app.js              # Camera capture, drag-drop upload, mask toggle, Chart.js
├── tests/                        # pytest unit & API integration tests
├── notebooks/train_colab.ipynb   # Google Colab GPU training notebook
├── requirements.txt
└── .env.example
```

---

## Setup

### 1. Python Environment (Python 3.10–3.12 recommended)
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Environment Configuration
Copy `.env.example` to `.env` if you want custom paths or lightweight CPU settings:
```bash
cp .env.example .env
```
Key environment variables:
- `FOOD_APP_CLASSIFIER_PATH`: path to `.keras` model (default `./model/food101_efficientnetb0.keras`)
- `FOOD_APP_CLASS_NAMES_PATH`: path to `class_names.json`
- `FOOD_APP_PORTION_MODEL_PATH`: path to `portion_head.pt`
- `FOOD_APP_DB_PATH`: SQLite DB path (default `./food_log.db`)
- `FOOD_APP_MAX_UPLOAD_MB`: upload limit in MB (default `10`)
- `FOOD_APP_SEGMENTATION_BACKEND`: `yolov8` (default), `sam`, `grabcut` (lightweight CPU), or `uec_deeplab` (requires the trained UEC checkpoint)
- `FOOD_APP_DEPTH_BACKEND`: `depth_anything` (default), `midas`, or `heuristic` (lightweight CPU)
- `FOOD_APP_PORTION_MODE`: `auto`, `learned`, `geometric`, or `blend`

---

## Datasets & Licensing Notes

1. **Food-101** (`http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz`)
   - Official split: `meta/train.txt` (75,750 images) and `meta/test.txt` (25,250 images).
   - Validation (12%) is carved strictly out of `train.txt`; `test.txt` is reserved solely for final evaluation.
   - **Data Quality Note**: As documented by the Food-101 authors, the official *training* images intentionally contain some label noise, mislabeled samples, and intense color/exposure variations, whereas the *test* set was manually cleaned.

2. **Nutrition5k** (`google-research-datasets/Nutrition5k`)
   - **License**: The Nutrition5k dataset is released by Google Research under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.
   - Contains overhead RGB imagery, RealSense depth maps, and kitchen-weighed gram/nutrition ground truth (`dish_metadata_cafe1.csv`, `dish_metadata_cafe2.csv`).

3. **Nutrition & Density Tables** (`nutrition/*.csv`)
   - `nutrition/nutrition_per_100g.csv` contains per-100 g class averages; rows with a note are approximate proxy profiles, not recipe-specific measurements. Masala dosa and dal makhani use recipe-specific values from the open-access [Indian Nutrient Databank (INDB)](https://www.anuvaad.org.in/indian-nutrient-databank/), recipes ASC146 and OSR139 ([source workbook](https://github.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-/blob/main/INDB.xlsx)). Values vary by recipe; verify against **IFCT (Indian Food Composition Tables)** or **USDA FoodData Central** for clinical or dietary use.
   - `nutrition/food_density.csv` uses approximate density estimates. Masala dosa and dal makhani still use clearly labeled density fallbacks (pancakes and hummus, respectively); this affects portion geometry but not their nutrition profile.

4. **Indian Food Dataset**
   - [SohlHealth/enhanced-indian-food-classification](https://huggingface.co/datasets/SohlHealth/enhanced-indian-food-classification) provides 15,404 labeled images across 43 Indian-food classes, with official train/validation/test splits and a CC BY 4.0 license. The downloader stores the images locally under `data/indian-food-43/`.
5. **Additional classification sources**
   - [Indian Food Images](https://huggingface.co/datasets/baira/indian_food_images) (20 classes) and [Massive Indian Foods Dataset](https://huggingface.co/datasets/shardulkamde/indian-foods-dataset) (15 classes) are downloaded from pinned Hugging Face revisions. The latter dataset card is tagged CC0; review image-level rights before redistribution.
   - [Khana](https://khana.omkarprabhu.in/) has 131,000+ images across 80 dishes. Its authors explicitly state that they do not own image copyrights and allow use only for non-commercial research and education. Keep its images and derived artifacts within that use unless you obtain further permission.
   - The official Food-101 download is approximately 5 GB. The dataset page does not grant blanket redistribution rights; use it for the authors' research purpose and do not redistribute its images.
6. **Segmentation data**
   - [UECFoodPixComplete](https://mm.cs.uec.ac.jp/uecfoodpix/index.html) contains 9,000 train and 1,000 test images with 103-class semantic masks; class IDs are stored in the red mask channel. Its terms restrict use to non-commercial research. It is semantic segmentation, not instance segmentation.

---

## Training & Evaluation

### Food-101 Classifier (Two-Stage Transfer Learning)
Quick smoke test on a subset of classes:
```bash
python -m src.train_classifier --download --subset 5 --epochs 2 --stage2-epochs 2 --max-per-class 60
python -m src.evaluate_classifier
```
Full 101-class training (local GPU or `notebooks/train_colab.ipynb`):
```bash
python -m src.train_classifier --download --epochs 10 --stage2-epochs 10 --batch-size 32 --unfreeze-layers 25 --fine-tune-lr 3e-5
```
The Windows GPU-trained model uses the legacy HDF5 format from TensorFlow 2.10; the app loads it with `tf-keras`, while continuing to support Keras archives.

At inference, CLIP compares the photo against the app's nutrition labels and trained food classes. The base weights are downloaded on the first prediction unless a locally fine-tuned encoder is available; inference uses the GPU when available. This is zero-shot matching, not a guarantee of recognizing every possible food; it returns the closest candidate. Indian dishes without their own nutrition-table entry use a clearly labeled nearest-food profile, so calorie and macro values are approximate. Confirm the dish and portion before logging.

### Download and Prepare the External Datasets
The full workflow fetches Food-101, the two additional Hugging Face datasets, Khana, UECFoodPixComplete, and the project's existing 43-class Indian-food source. It needs substantial free disk space (roughly 15 GB of downloads plus extracted files) and internet access:
```bash
python -m src.prepare_external_datasets
```

If a request is temporarily disconnected, the downloader retries it. To stop the command, press `Ctrl+C`; completed downloads are kept, and running the same command again resumes preparation.

The preparation step validates labels and image files, removes corrupt images, merges only explicit label synonyms, and removes exact and near-duplicate clusters before producing `data/merged_food_manifest.csv`. Duplicate clusters cannot cross train/validation/test splits; official test splits are retained, and validation is carved only from training data where needed. Training uses class-balanced sampling rather than changing the evaluation distribution.
These sources expand coverage but do not represent every regional Indian dish, recipe, or presentation.

Khana is restricted to non-commercial educational/research use; UECFoodPixComplete is restricted to non-commercial research. The workflow downloads them only to local data folders and does not commit dataset images. Confirm the dataset terms before distributing trained weights or deploying the app commercially. Food-101 and the Hugging Face mirrors also require review of their dataset cards/terms.

### Fine-tune and Compare the Existing CLIP Classifier
```bash
python -m src.train_merged_food_classifier --epochs 5 --batch-size 8 --max-per-class 1000
```
This fine-tunes the last CLIP vision blocks and trains a balanced supervised head. It compares the old and candidate pipelines on identical validation and held-out test manifests, reporting accuracy, macro precision/recall/F1, weighted F1, per-class results, and baseline/candidate confusion matrices. The best epoch and deployment decision use validation macro-F1; the test split is reserved for final reporting. The candidate is promoted only when its validation macro-F1 improves, and prior local model artifacts are retained as rollback files. If the candidate does not improve, the existing application model remains active.

### Train the Separate Food Segmenter
```bash
python -m src.train_uec_segmenter --epochs 12 --batch-size 2
```
To continue from the saved best checkpoint, add `--resume`:
```bash
python -m src.train_uec_segmenter --resume --epochs 12 --batch-size 2
```
The trainer uses UECFoodPixComplete masks, validates image/mask pairs, removes duplicate clusters before splitting, creates validation data only from the official training split, selects by validation foreground mIoU, and reports pixel accuracy, mIoU, precision, recall, F1, and a pixel confusion matrix on the remaining official test images. Test images are never moved into training; any corrupt or duplicate test entries are excluded and counted in the report. Its semantic predictions are converted to connected food regions. To use the trained model without removing the existing YOLO/SAM/GrabCut options, set `FOOD_APP_SEGMENTATION_BACKEND=uec_deeplab`; the default backend remains unchanged.

### Nutrition5k Portion Regression Head
```bash
python -m src.train_portion --download --max-dishes 400 --epochs 40
python -m src.evaluate_portion
```

### Self-Collected 30-Meal Kitchen-Scale Protocol
To evaluate real-world accuracy on your own 30+ weighed meals (photographed overhead and at 45° with a coin/card reference):
1. Create a CSV with columns `image_path,food_class,actual_grams,angle,reference_present`.
2. Run:
   ```bash
   python -m src.evaluate_portion --self-collected-csv path/to/my_30_meals.csv
   ```
   This outputs `model/self_collected_eval_report.json` with per-class MAE in grams and kcal.

### Measured Benchmarks

- **Classifier (EfficientNetB0, all 101 Food-101 classes, 10+10 epochs)**:
  - **Top-1 Test Accuracy**: `76.38%` (`n = 25,250`)
  - **Top-5 Test Accuracy**: `93.77%` (`n = 25,250`)
  - Split: 66,660 train / 9,090 validation / 25,250 official test images.
  - Saved artifacts: `model/food101_efficientnetb0.keras`, `model/class_names.json`, `model/training_curves.png`, `model/training_history.json`.
- **Previous subset benchmark (10 Food-101 classes, 5+5 epochs)**:
  - **Top-1 Test Accuracy**: `83.46%` (`n = 260`)
  - **Top-5 Test Accuracy**: `99.62%` (`n = 260`)
  - These historical metrics are recorded in `model/eval_metrics.json` and do not describe the current 101-class checkpoint.

- **Portion Model (Nutrition5k overhead RGB/depth, 150 dishes: 102 train / 18 val / 30 held-out test)**:
  - **Learned Regression Head (`PortionRegressorNet`)**: **MAE = `75.15 g`**, **MAPE = `33.2%`** (`RMSE = 100.74 g`)
  - **Full End-to-End `InferencePipeline` on held-out split (`n = 30`)**: **MAE = `72.97 g`**, **MAPE = `33.44%`**, **RMSE = `99.22 g`**
  - **Pure Geometric Baseline on the historical split (`n = 30`)**: MAE = `382.57 g`, MAPE = `372.44%`. These historical metrics describe the earlier geometric implementation and do not validate the corrected volume/density formula.
  - Saved artifacts: `model/portion_head.pt`, `model/portion_train_report.json`, `model/portion_eval_report.json`, `model/portion_eval_scatter.png`.
  - The geometric fallback now uses mask pixel count / calibrated `(px/cm)²` for area, then `area × relative-depth height` for volume and `volume × food density` for weight. The displayed height/volume are made consistent with the final selected learned/geometric weight; the depth-derived height is shown separately as a non-metric prior.
  - A single RGB image cannot provide exact physical height or weight. Calibration, depth, segmentation, the learned Nutrition5k regression head, and food density all introduce uncertainty, so output remains an estimate with an interval. Include a coin/card or known-size plate for improved scale.

- **Failure Modes Observed**:
  - **Soups / broth dishes** (`ramen`, `pho`, `miso_soup`) and **liquid-heavy bowls**: flat top surface hides true bowl depth and solid-to-liquid ratio.
  - **Mixed / stacked dishes** (`hamburger`, `lasagna`, `bibimbap`): hidden fillings or dense layers under toppings cause monocular depth ambiguity.
  - **Uncalibrated photos**: when no coin, card, or circular plate rim is clearly detected, scale defaults to an assumed 26 cm plate and flags low confidence.
  - **Confidence scores** shown by the app are CLIP softmax match scores among this app's candidate labels, not guaranteed probabilities that the food identity is correct.

---

## Running the Web App & Tests

### Flask Web App + REST API
```bash
python app.py
# Open http://127.0.0.1:5000
```
API Endpoints:
- `POST /api/predict` — top-3 food predictions + confidence
- `POST /api/estimate_portion` — multi-item segmentation, depth/scale calibration, grams range, mask overlay & nutrition
- `POST /api/calculate` — `{food, grams}` -> estimated kcal, carbs, protein, fat
- `POST /api/log` — save confirmed meal entry to SQLite
- `GET /api/history?date=YYYY-MM-DD` — meal log for date
- `GET /api/summary?date=YYYY-MM-DD` — daily totals & 7-day trend
- `DELETE /api/log/<id>` — delete entry

### Streamlit Prototype
```bash
streamlit run app_streamlit.py
```

### Free Hosting (Streamlit Community Cloud)

The existing Streamlit app can be hosted for free on [Streamlit Community Cloud](https://share.streamlit.io/). This is a better fit than Vercel for this Python app and its machine-learning dependencies.

1. Push this repository to GitHub. The repository must be accessible to Streamlit Community Cloud.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) and choose **Create app**.
3. Select this repository and branch, set **Main file path** to `app_streamlit.py`, and deploy. Python 3.12 is the recommended runtime.
4. Wait for the first build to finish. The first food analysis downloads the CLIP and depth model weights, so it may take a while.

`requirements.txt` installs CPU-only PyTorch for hosted environments; GPU training will require installing a CUDA-enabled PyTorch build separately.

This free deployment is suitable for a demo, not durable meal history: the app stores logs in local SQLite, and the hosting filesystem may be reset when the app restarts or redeploys. Use a hosted database if meal history must persist.

### Unit & API Tests
```bash
pytest -v
```

---

## Limitations

- Calorie and macronutrient estimates depend heavily on **portion size, exact ingredients, and cooking method** (which vary widely even within one Food-101 label).
- **Hidden food, depth ambiguity, and mixed dishes** (e.g., curries, soups, burritos, stacked burgers, salads with buried proteins) reduce monocular weight estimation accuracy.
- The GrabCut fallback separates sufficiently large disconnected foreground regions without a fixed item limit, but touching foods or foods blending into the plate may still be returned as one region; segmentation is not guaranteed for every image.
- If automatic segmentation misses items, use **Select food manually** in the web preview and draw an outline around each food item. Each outline becomes a separate segmentation mask and area; outline detail is not capped, and accuracy depends on how closely each outline follows the food boundary.
- **Added cooking oil, butter, sugar, and sauces** cannot be reliably seen in a single RGB photo and can dramatically shift calorie density.
- **Calorie accuracy is evaluated separately from classification accuracy**: even a 100% correct food label will produce calorie errors if the portion weight or recipe density differs from the class average.
- All outputs are labeled **"estimated"** and users can always adjust the dish label and grams slider before logging.

## Future Scope (Modular Extension Hooks)

The `src/` modules are decoupled so future extensions can plug in without rewriting the API or UI:
- Real-time camera frame streaming / WebSocket recognition
- Personalized daily macro targets and diet recommendations
- Native mobile app client consuming the Flask REST endpoints
- Expanded regional Indian dishes & custom IFCT nutrition entries in `nutrition/*.csv`

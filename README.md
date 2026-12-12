# Driver Behaviour Classification with YOLOv8

[![CI](https://github.com/MohandAmr/driver-behaviour-classification-yolov8/actions/workflows/ci.yml/badge.svg)](https://github.com/MohandAmr/driver-behaviour-classification-yolov8/actions/workflows/ci.yml)

Classifies what a driver is doing from an in-car camera image into **10 behaviours**, including drowsiness, phone distraction and mirror checks, using a fine-tuned **YOLOv8 classification** model in PyTorch.

**Graduation project.** B.Sc. in Computers and Artificial Intelligence, Faculty of Computers and Artificial Intelligence, Cairo University (2024). **Grade: A+**

## The 10 classes

| # | Class | What it looks like | Unsafe? |
|---|---|---|---|
| 0 | `safe_driving` | Both hands on the wheel, eyes on the road | |
| 1 | `texting` | Typing on a phone with either hand | yes |
| 2 | `phone_call` | Holding a phone to the ear | yes |
| 3 | `drinking` | Drinking from a cup or bottle | yes |
| 4 | `operating_radio` | Reaching for the radio or dashboard controls | yes |
| 5 | `reaching_behind` | Turning round to reach into the back seat | yes |
| 6 | `hair_and_makeup` | Fixing hair or applying make-up | yes |
| 7 | `talking_to_passenger` | Head turned towards the passenger | yes |
| 8 | `drowsy` | Eyes closed, yawning or head nodding | yes |
| 9 | `checking_mirror` | Short glance at a side or rear-view mirror | |

`checking_mirror` is its own class on purpose. A head turned to the side looks a lot like `talking_to_passenger`, but checking the mirror is a safe and necessary action. A system that flags it would raise false alarms all the time.

## How it works

```
raw datasets ──► prepare_data.py ──► train / val / test ──► train.py ──► best.pt
                 (map folders to        (no driver in           (YOLOv8-cls,     │
                  10 classes, split      two splits)             fine-tuned)     ▼
                  by driver)                                    evaluate.py ──► report
                                                                predict.py  ──► image / video / webcam
```

### 1. Dataset pipeline ([`src/driver_behaviour/data.py`](src/driver_behaviour/data.py))

- **Several sources, one label set.** [`configs/data.yaml`](configs/data.yaml) lists each raw dataset and maps its folders onto the 10 classes. For example, State Farm's `c1` (texting, right hand) and `c3` (texting, left hand) both become `texting`. Drowsiness and mirror-check images come from separate sources.
- **Split by driver, not by image.** Consecutive frames of the same driver are almost identical. A random split would put near-duplicates in both train and test and inflate the score. When a source lists which driver is in each image, whole drivers are assigned to one split. `prepare_data.py` checks this and stops if any driver appears in two splits. Sources without driver IDs are split per class (stratified).
- **Output in the YOLOv8 classification layout:** `data/processed/{train,val,test}/<class>/*.jpg`, with a per-class count table and a warning for any class missing from val or test.

### 2. Training ([`scripts/train.py`](scripts/train.py))

Fine-tunes an ImageNet-pretrained `yolov8s-cls` checkpoint with early stopping. The augmentation is chosen for an in-car camera:

- **No horizontal flip.** The camera is mounted in a fixed place, so a mirrored car is a view the model never sees in use. Flipping also swaps which hand holds the phone.
- **Strong brightness and saturation jitter**, because lighting in a car changes a lot (night, tunnels, sun glare).
- **Random erasing,** so the model cannot rely on a single cue such as the phone alone.

### 3. Evaluation and failure analysis ([`scripts/evaluate.py`](scripts/evaluate.py))

Runs on the held-out test drivers and writes to `reports/`:

- `report.md`: top-1 accuracy, macro F1 and precision / recall / F1 for every class
- `confusion_matrix.png`: row-normalised, showing which behaviours get confused with which
- the 5 most common confusions (for example `talking_to_passenger -> checking_mirror`)
- `failure_cases.png`: a grid of the most confident wrong predictions, and `failures.csv` with every mistake, for looking at the actual images behind each error

### 4. Inference ([`scripts/predict.py`](scripts/predict.py))

Works on an image, a folder, a video file or a webcam. For video, class probabilities are averaged over the last few frames so the label does not flicker. An **alert** is shown only when an unsafe behaviour lasts longer than a set time (2 s by default), so a quick glance does not trigger it.

### 5. Serving ([`src/driver_behaviour/api.py`](src/driver_behaviour/api.py))

A **FastAPI** service wraps the trained model and runs in **Docker**:

| Method | Path | Returns |
|---|---|---|
| `GET` | `/health` | service status and whether a model is loaded |
| `GET` | `/classes` | the 10 classes and which ones are unsafe |
| `POST` | `/predict` | upload an image, get the behaviour, its confidence, the top 3 and the inference time |

The model loads once, on the first request. Uploads over 10 MB get `413`, files that are not images get `400`, and requests before a model is loaded get `503` instead of crashing. Interactive docs are at `/docs`.

```bash
docker build -t driver-behaviour-api .
docker run -p 8000:8000 -v "$(pwd)/runs/train/driver_behaviour/weights:/models" driver-behaviour-api
curl -F "file=@frame.jpg" http://localhost:8000/predict
```

Without Docker: `uvicorn driver_behaviour.api:app --app-dir src --port 8000`, with `MODEL_WEIGHTS` pointing at `best.pt`.

**GitHub Actions** runs the unit tests on every push, then builds the Docker image, starts the container and checks its endpoints.

## Quick start

```bash
git clone https://github.com/MohandAmr/driver-behaviour-classification-yolov8.git
cd driver-behaviour-classification-yolov8
pip install -r requirements.txt
```

### Get the data

1. **State Farm Distracted Driver Detection**, for 8 of the 10 classes. Download it from [Kaggle](https://www.kaggle.com/c/state-farm-distracted-driver-detection/data). You need to accept the competition rules first.
   ```bash
   kaggle competitions download -c state-farm-distracted-driver-detection -p data/raw
   unzip data/raw/state-farm-distracted-driver-detection.zip -d data/raw/state-farm
   ```
2. **Drowsiness:** put closed-eye and yawning images in `data/raw/drowsiness/closed_eyes/` and `data/raw/drowsiness/yawn/`. Any driver drowsiness dataset with one folder per state works.
3. **Mirror checks:** put frames of drivers glancing at a mirror in `data/raw/mirror_checks/mirror/`.

If your folders are named differently, edit [`configs/data.yaml`](configs/data.yaml).

### Run

```bash
python scripts/prepare_data.py --config configs/data.yaml --out data/processed
python scripts/train.py --data data/processed --model yolov8s-cls.pt --epochs 40
python scripts/evaluate.py --weights runs/train/driver_behaviour/weights/best.pt
python scripts/predict.py --weights runs/train/driver_behaviour/weights/best.pt --source 0   # webcam
```

No local GPU? Upload the repo to Google Colab, select a GPU runtime and run the same commands with `!` in front.

### Tests

```bash
pytest -q
```

The tests cover the class mapping, the driver-level split (no leakage, reproducible, stratified), the metrics code and every API endpoint, including its error cases. The API tests use a stand-in model, so they need neither PyTorch nor trained weights (`pip install -r requirements-test.txt` is enough).

## Results

### Speed

Measured with [`scripts/benchmark.py`](scripts/benchmark.py): a 640×480 camera frame through the full predict call (resize, normalise, forward pass) at 224 px, 200 runs after 20 warm-up runs, on an AMD Ryzen 5 3600 CPU with no GPU.

| Model | Mean time per frame | p95 | Throughput |
|---|---|---|---|
| YOLOv8n-cls | 12.8 ms | 15.3 ms | 78 FPS |
| YOLOv8s-cls (default) | 17.4 ms | 19.2 ms | 57 FPS |

Both are well above a 30 FPS camera, so real-time use needs no GPU. These runs use the ImageNet checkpoints with their 1000-class head; a fine-tuned 10-class model is slightly faster (11.5 ms vs 12.8 ms for YOLOv8n-cls).

### Accuracy

_To be added after training: test accuracy, macro F1, the per-class table, the confusion matrix and the failure case grid from `reports/`._

## Project structure

```
configs/data.yaml            raw sources and how their folders map to the 10 classes
src/driver_behaviour/
    classes.py               the 10 classes and which ones are unsafe
    data.py                  collecting, mapping, leakage-free splitting, writing the layout
    metrics.py               per-class metrics, confusion matrix, failure grid
    service.py               loads a checkpoint once and classifies single images
    api.py                   FastAPI service: /health, /classes, /predict
scripts/
    prepare_data.py          build data/processed from the raw sources
    train.py                 fine-tune YOLOv8-cls
    evaluate.py              test-set report with failure analysis
    predict.py               image / folder / video / webcam inference with alerts
    benchmark.py             per-frame inference speed
tests/                       pytest unit tests (data, metrics, API)
Dockerfile                   CPU image serving the API
.github/workflows/ci.yml     tests, then Docker build and container smoke test
```

## Author

**Mohand Amr Mostafa** · [GitHub](https://github.com/MohandAmr)

MIT License

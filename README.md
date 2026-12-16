# 🩺 Pneumonia vs. Normal Classifier - Chest X-Ray Detection with MLflow

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange.svg)](https://pytorch.org/)
[![torchvision](https://img.shields.io/badge/torchvision-Transfer%20Learning-red.svg)](https://pytorch.org/vision/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2.svg)](https://mlflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Pneumonia vs. Normal Classifier** is a PyTorch-based deep learning project that classifies grayscale chest X-ray images into **Pneumonia** or **Normal**. It fine-tunes transfer-learning architectures including CheXNet (DenseNet121), DenseNet201, and AlexNet, while logging parameters, metrics, and model checkpoints with MLflow.

---

## ✨ Key Features

### 🎯 1. Binary Chest X-Ray Classification
- Classifies grayscale X-ray images into **Pneumonia** and **Normal** classes.
- Dataset map is built from `NORMAL`, `PNEUMONIA`, `train`, `test`, and `val` folders.

### ⚡ 2. Transfer Learning Architectures
- Fine-tunes **CheXNet (DenseNet121)**, **DenseNet201**, and **AlexNet** pretrained on ImageNet.
- The first convolution is modified to accept single-channel grayscale input and the classifier head is replaced for 2-class output.

### 🔍 3. Data Preprocessing Pipeline
- Resizes images to a constant 256×256 and center-crops to 224×224.
- Applies augmentation (random rotation, color jitter) and `RandomOverSampler` to balance classes.
- Label-encodes class labels and saves the encoder with `joblib`.

### 📊 4. MLflow Experiment Tracking
- Logs static parameters (epochs, learning rate) and per-epoch metrics including loss and F1 score.
- Supports model checkpoints via `mlflow.pytorch` inside each training run.

### 🧪 5. Early Stopping & Checkpoints
- Custom `EarlyStopping` monitors validation loss with configurable patience and minimum delta.
- Trained weights are saved as `.pth` state dicts per architecture.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Chest X-Ray Images] --> B[Data_Resizing Notebook]
    B --> C[Augmentation & RandomOverSampler]
    C --> D[label_encoder Notebook]
    D --> E[Loading_data Notebook]
    E --> F[DataLoaders]
    F --> G[Transfer Learning Model]
    G --> H[MLflow Tracking]
    H --> I[Early Stopping]
    I --> J[Evaluation & Checkpoint Saving]
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Programming Language**: Python
- **Deep Learning**: PyTorch, torchvision (DenseNet121, DenseNet201, AlexNet)

### Data & Processing
- **Image Processing**: PIL, OpenCV, torchvision transforms
- **Class Balancing**: imbalanced-learn (RandomOverSampler)
- **Encoding**: scikit-learn (LabelEncoder, joblib)

### Experimentation & Tracking
- **Experiment Tracking**: MLflow

### Visualization & Metrics
- **Libraries**: matplotlib, seaborn, scikit-learn (confusion matrix, classification report, F1)

---

## 🚀 Getting Started

### Prerequisites
- **Python**: 3.x
- **CUDA GPU**: Recommended for faster training

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/pneumonia_vs_normal_with_mlflow.git
cd pneumonia_vs_normal_with_mlflow
```

### 2. Install Dependencies
```bash
python -m venv venv
```

- **Windows**: `venv\Scripts\activate`
- **macOS/Linux**: `source venv/bin/activate`

```bash
pip install -r requirements.txt
```

### 3. Train the Models
Run the notebooks interactively in the following order:

1. `notebooks/Preprocessing/Data_Resizing.ipynb`
2. `notebooks/Preprocessing/label_encoder.ipynb`
3. `notebooks/Training/Loading_data.ipynb`
4. `notebooks/Training/chex_net.ipynb` (or `dense_net.ipynb` / `alex_net.ipynb`)

### 4. View MLflow Tracking
```bash
mlflow ui
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

---

## 🧪 Testing & Verification

There are no automated tests in this repository. To verify the pipeline:

- Confirm the CSV data map follows the expected format: `img_path,clas,split`.
- After each training run, check that the MLflow UI shows logged parameters and metrics (loss, F1 score).
- Review the classification report and confusion matrix produced in the evaluation step of each training notebook.

---

## 📁 Project Structure

```text
pneumonia_vs_normal_with_mlflow/
├── notebooks/
│   ├── Preprocessing/
│   │   ├── Data_Resizing.ipynb        # Data map, augmentation & resizing to 224x224
│   │   └── label_encoder.ipynb        # Label encoding of classes
│   └── Training/
│       ├── Loading_data.ipynb         # Custom dataset & DataLoaders
│       ├── chex_net.ipynb             # CheXNet (DenseNet121) training
│       ├── dense_net.ipynb            # DenseNet201 training
│       └── alex_net.ipynb             # AlexNet training
├── .gitignore
└── README.md
```

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.


## Clean benchmark (December 2026)

### Pipeline

```mermaid
flowchart LR
  A[Kaggle chest X-rays<br/>resized originals, no _aug files] --> B[make_splits.py<br/>official test kept as is]
  B --> C[train / val<br/>patient-grouped, stratified<br/>no oversampling copies]
  B --> D[test: 234 normal / 390 pneumonia]
  C --> E[benchmark.py<br/>AlexNet / DenseNet121 / EfficientNet / ResNet50<br/>x 3 seeds]
  E -->|early stop on val AUROC| F[score test once<br/>AUROC + CI, recall, specificity]
  D --> F
```

The legacy `train/` folder also contained copies of every test image; that is the leak this pipeline removes.

One patient-grouped split (train/val from the official train+val pool, 264 patients that also occur in the official test removed from train), the official 624-image test set, identical recipe for every backbone (ImageNet weights, AdamW 1e-4, class-weighted loss, light augmentation, early stop on val AUROC), 3 seeds, threshold 0.5. The legacy `train/` folder contained copies of all test images (`reports/split_audit.md`), so earlier numbers are not trustworthy.

| Model | Test AUROC | Accuracy | Pneumonia recall | Specificity | F1 |
|---|---|---|---|---|---|
| alexnet | 0.981 ± 0.004 | 0.923 ± 0.010 | 0.958 ± 0.038 | 0.863 ± 0.037 | 0.939 ± 0.010 |
| densenet121 | 0.984 ± 0.004 | 0.931 ± 0.007 | 0.986 ± 0.008 | 0.838 ± 0.030 | 0.947 ± 0.004 |
| efficientnet | 0.981 ± 0.002 | 0.928 ± 0.009 | 0.980 ± 0.004 | 0.842 ± 0.024 | 0.945 ± 0.006 |
| resnet | 0.983 ± 0.003 | 0.933 ± 0.011 | 0.974 ± 0.013 | 0.865 ± 0.050 | 0.948 ± 0.007 |

### Figures

![Confusion matrices](figures/pneumonia_confusion.png)
![ROC](figures/pneumonia_roc.png)
![Grad-CAM](figures/pneumonia_gradcam.png)

Grad-CAM (DenseNet121, seed 42): correct pneumonia cases light up the lung fields; some normal images also fire on image borders or annotation corners, so the model is not purely looking at the lungs. Regenerate with `uv run python scripts/make_figures.py` (needs the trained checkpoints from `benchmark.py`).

Mean ± std over seeds 42/43/44. All four are statistically close; specificity (normal X-rays flagged as pneumonia, 7-20%) is the weak spot, partly the known train/test shift of this dataset. Reproduce: `uv sync`, `uv run python scripts/make_splits.py`, `uv run python benchmark.py --model densenet121 --seed 42`. Images are the 224px center-crops rebuilt from the original files (full originals are re-downloadable with a Kaggle token).

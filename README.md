# Wearable Intelligence Through Multimodal Sensor Fusion

A PyTorch project exploring human activity recognition from smartphone inertial-sensor data. It compares accelerometer-only, gyroscope-only, and combined accelerometer–gyroscope models to investigate whether sensor fusion improves activity classification.

## Project question

> Does combining accelerometer and gyroscope signals improve human activity recognition compared with using either sensor independently?

## Dataset

This project uses the **UCI Human Activity Recognition Using Smartphones (UCI HAR)** dataset. It contains recordings from 30 participants performing six activities while carrying a waist-mounted smartphone. The inertial signals are sampled at 50 Hz and provided in fixed windows of 128 samples.

The six target activities are:

1. Walking
2. Walking upstairs
3. Walking downstairs
4. Sitting
5. Standing
6. Laying

Although the dataset was collected using a smartphone rather than a smartwatch, it is relevant to mobile and wearable intelligence because it contains inertial measurements commonly available from wearable devices.

## Model and experiments

The project uses a 1D convolutional neural network (CNN). In the fusion configuration, separate branches process the three-axis accelerometer and gyroscope signals. Their learned feature representations are concatenated and passed to a classifier.

Three configurations are compared:

- **Accelerometer:** acceleration signals only.
- **Gyroscope:** angular-velocity signals only.
- **Sensor fusion:** both sensor modalities.

This is a modality ablation comparison: it evaluates how performance changes when each sensor source is used independently or together.

## Test-set results

The following results were obtained from the official UCI HAR test split (2,947 windows):

| Configuration | Accuracy | Macro-F1 |
|---|---:|---:|
| Accelerometer only | 77.40% | 75.69% |
| Gyroscope only | 70.31% | 69.83% |
| **Accelerometer + gyroscope** | **83.95%** | **83.49%** |

![Bar chart comparing test accuracy and macro-F1 for the accelerometer, gyroscope, and sensor-fusion models](results/sensor_modality_comparison.png)

The fusion model achieved the highest test accuracy and macro-F1. Its accuracy was **6.55 percentage points higher** than the accelerometer-only model and **13.64 percentage points higher** than the gyroscope-only model. This result is consistent with the idea that the two inertial sensors provide complementary information for activity recognition.

### Per-class results for the fusion model

| Activity | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Walking | 0.93 | 0.95 | 0.94 |
| Walking upstairs | 0.93 | 0.93 | 0.93 |
| Walking downstairs | 0.98 | 0.97 | 0.97 |
| Sitting | 0.87 | 0.41 | 0.56 |
| Standing | 0.65 | 0.92 | 0.76 |
| Laying | 0.82 | 0.87 | 0.84 |

The comparatively low recall for **Sitting** indicates that many sitting windows were not identified as sitting. The confusion matrix can help reveal which other activities were predicted instead. This is a useful direction for further error analysis.

## Repository structure

```text
wearable-intelligence-sensor-fusion/
├── data/                  # Downloaded dataset (not committed to Git)
├── notebooks/
│   └── sensor_fusion_walkthrough.ipynb
├── results/
│   └── sensor_modality_comparison.png
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

Python 3.10 or newer is recommended.

### 1. Create and activate a virtual environment

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download and prepare the data

From the repository root, run:

```bash
python -m src.data
```

The dataset will be downloaded and extracted into `data/`.

### 4. Train the models

```bash
python -m src.train
```

The training script trains the three configurations and saves the best validation-loss checkpoint for each in `outputs/`.

### 5. Evaluate the saved models

```bash
python -m src.evaluate
```

Evaluation reports accuracy, macro-F1, and per-class classification metrics on the official test split. It also saves confusion-matrix plots in `outputs/`.

## Methodological notes and limitations

- The official UCI HAR training and test partitions are kept separate; the test partition is not used for model selection.
- A validation subset is randomly sampled at the **window level** from the official training partition. This is not a participant-wise validation split, so windows from the same participant may occur in both training and validation subsets. A participant-wise validation design would provide a stricter assessment of generalisation to unseen people.
- Normalisation statistics are calculated using the training subset only and then applied to the validation and test data.
- The reported figures are from one training run with a fixed random seed. Repeated runs with different seeds and uncertainty estimates would be needed to assess result variability and statistical significance.
- The model is a learning/portfolio project, not a clinical or production-ready activity-recognition system.

## Possible future improvements

- Use participant-wise validation within the official training partition.
- Repeat experiments across multiple random seeds and report mean and standard deviation.
- Inspect confusion matrices and analyse sitting-versus-standing errors.
- Compare the CNN with a classical baseline such as a random forest.
- Test robustness when one sensor modality is unavailable or noisy.
- Compare early fusion with the two-branch fusion architecture.

## Dataset citation

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. Proceedings of the 21st International European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN).

Dataset page: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

## Disclaimer

This repository is an independent educational portfolio project. It is not affiliated with the UCI Machine Learning Repository or Constructor University, and it does not claim a novel model architecture.

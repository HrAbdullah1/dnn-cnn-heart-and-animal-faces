# Deep Neural Networks & CNNs: Heart Disease and Animal Faces

Two deep learning models built from scratch with TensorFlow/Keras, each improved through controlled experiments:

| Part | Task | Model | Test accuracy |
|---|---|---|---:|
| 1 | Heart disease prediction (tabular) | Fully connected DNN | **89–91%** |
| 2 | Animal face classification: cat / dog / wild | CNN (4 conv blocks) | **97%** |

> Assignment for **EMAI-641 Deep Learning**, Professional Master in Artificial Intelligence, King Abdulaziz University (Fall 2025).

<p align="center"><img src="images/animal_samples.png" width="420"> <img src="images/cnn_best_confusion_matrix.png" width="340"></p>

---

## Part 1: DNN for heart disease prediction

**Data:** [UCI Heart Disease (Kaggle)](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset), 1,025 records × 13 clinical features, balanced target. Included in [`data/`](data/).

**Preprocessing:** one-hot encoding of categorical features (`cp`, `restecg`, `slope`, `ca`, `thal`), standardization of continuous features, 60/20/20 train/validation/test split.

**Experiments**

| Model | Architecture | Learning rate | Test acc. |
|---|---|---:|---:|
| Baseline | 27 → 8 → 4 → 1 | 0.01 | **91%** |
| Exp. 1 | + extra 2-unit layer, 200 epochs | 0.01 | 89% (recall on disease = **1.00**) |
| Exp. 2 | 8 → 4 → 4 → 1, early stopping | 0.1 | 87% |

Even a tiny network (~265 parameters) works well on this data. Experiment 1 caught every disease case, at the cost of more false alarms. That trade-off is often the right one in medical screening.

<p align="center"><img src="images/heart_correlation.png" width="460"> <img src="images/dnn_confusion_matrix.png" width="330"></p>

> **Note:** this Kaggle version of the UCI dataset has many duplicated rows (only ~300 unique patients), so identical records can land in both train and test. De-duplicating before splitting would give a more conservative estimate.

---

## Part 2: CNN for animal face classification

**Data:** [Animal Faces-HQ (AFHQ)](https://www.kaggle.com/datasets/andrewmvd/animal-faces), 16,130 images, 3 balanced classes. Split into 11,706 train / 2,924 validation / 1,500 test, resized to 128×128.

**Experiments**

| Model | Architecture | Test acc. |
|---|---|---:|
| Baseline | 2 conv blocks (32, 64) → Dense 128, dropout | 95% |
| Exp. 1 | 3 conv blocks (32, 64, 64), learning rate raised to 0.01 | 86% |
| **Exp. 2 (best)** | **4 conv blocks (32→256) → Dropout 0.4 → Dense 256 → Dropout 0.4**, EarlyStopping | **97%** |

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Cat | 0.99 | 0.97 | 0.98 |
| Dog | 0.96 | 0.97 | 0.96 |
| Wild | 0.96 | 0.97 | 0.97 |

The deeper network with dropout before *and* after the dense layer generalized best. Early stopping picked epoch 4 (val. accuracy 95.9%). The remaining errors are mostly dogs and wild animals (foxes, wolves) that look alike:

<p align="center"><img src="images/cnn_misclassified.png" width="600"></p>

---

## Project structure

```
dnn-cnn-heart-and-animal-faces/
├── data/
│   ├── heart.csv
│   └── afhq/              # download from Kaggle (not committed)
├── notebooks/dnn_cnn_heart_animal_faces.ipynb
├── images/
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
# Download AFHQ from Kaggle and extract it so you have data/afhq/train and data/afhq/test
jupyter notebook notebooks/dnn_cnn_heart_animal_faces.ipynb
```

## Tech stack

Python · TensorFlow/Keras · scikit‑learn · pandas · NumPy · Matplotlib · Seaborn

# 🌌 Kepler Exoplanet Finder
### AI-Powered Classification of Planet Candidates Using Kepler Light Curves

![Project Status](https://img.shields.io/badge/Status-In%20Development-orange)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-yellow)
![Domain](https://img.shields.io/badge/Domain-Astronomy%20%7C%20AI%2FML-purple)

## 📌 Overview

**Kepler Exoplanet Finder** is a machine learning project focused on identifying potential exoplanet transit signals from astronomical light-curve data collected by NASA's Kepler Space Telescope.

The project aims to develop a deep learning system capable of distinguishing between **planet candidates (PC)** and **non-planetary signals**, including astrophysical false positives (AFP) and non-transiting phenomena (NTP).

The proposed approach uses a **dual-view Convolutional Neural Network (CNN)** to analyse two complementary representations of a star's brightness variation:

- **Global View:** Captures the overall behaviour of the light curve across an entire orbital phase.
- **Local View:** Focuses on the region surrounding the predicted transit event to identify transit-related patterns.

By combining these two perspectives, the project aims to build a classification pipeline that considers both the broader stellar behaviour and the detailed characteristics of potential transit signals.

> **Important:** A planet candidate is not necessarily a confirmed exoplanet. This project aims to classify Kepler catalogue dispositions, not independently confirm the existence of planets.

---

## 🎯 Project Objectives

1. Retrieve real astronomical light-curve data from NASA's Kepler mission.
2. Understand and process Kepler Threshold Crossing Event (TCE) catalogue data.
3. Clean, normalize and prepare light curves for machine learning.
4. Fold light curves using their corresponding orbital periods and transit epochs.
5. Generate global and local phase-folded representations.
6. Develop a dual-view CNN architecture for classification.
7. Evaluate model performance using appropriate classification metrics.
8. Investigate the reliability of predictions and the characteristics of false-positive signals.

---

## 🔭 Background: How Does Transit-Based Exoplanet Detection Work?

One of the methods used to detect exoplanets is the **transit method**.

When a planet passes in front of its host star from our viewing perspective, it blocks a small fraction of the star's light. This produces a temporary decrease in observed brightness.

Astronomers record these brightness variations in a graph called a **light curve**.

Repeated dips at approximately regular intervals can indicate a possible planetary transit.

However, not every dip represents a planet. Binary stars, instrumental effects, stellar variability and other astronomical phenomena can produce similar signals.

This makes automated classification an interesting application of machine learning and deep learning.

---

## 🛰️ Dataset and Data Sources

The project uses data from NASA's **Kepler mission**, particularly the DR24 Threshold Crossing Event (TCE) catalogue and associated Kepler long-cadence light curves.

### 1. Kepler TCE Catalogue

The TCE catalogue provides information about detected threshold-crossing signals, including:

- Kepler Input Catalog ID (KIC)
- Orbital period
- Transit epoch
- Transit duration
- Transit depth
- Disposition labels

The project focuses on three catalogue dispositions:

| Disposition | Description | Target Label |
|---|---|---:|
| PC | Planet Candidate | 1 |
| AFP | Astrophysical False Positive | 0 |
| NTP | Non-Transiting Phenomenon | 0 |

The classification task is therefore a binary classification problem:

- `1` → Planet Candidate
- `0` → Non-planetary catalogue disposition

### 2. Kepler Light Curves

Light curves are retrieved using the Python package **Lightkurve**.

The retrieved observations contain stellar brightness measurements over time, which are used to construct the input representations for the classification model.

**Data sources:**

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [NASA Kepler Mission](https://science.nasa.gov/mission/kepler/)
- [Lightkurve Documentation](https://lightkurve.github.io/lightkurve/)

---

## ⚙️ Project Methodology

The planned system consists of several stages.

### Stage 1: TCE Data Retrieval and Label Preparation

The DR24 TCE catalogue is retrieved and filtered to retain the PC, AFP and NTP dispositions.

Binary target labels are assigned:

```python
labelled_df = df[
    df["av_training_set"].isin(["PC", "AFP", "NTP"])
].copy()

labelled_df["target"] = (
    labelled_df["av_training_set"] == "PC"
).astype(int)
```

### Stage 2: Dataset Splitting

The dataset is divided into training, validation and testing subsets.

A group-based splitting strategy using the Kepler Input Catalog ID (`kepid`) is employed.

This is important because multiple TCEs may belong to the same star. Splitting by individual TCE rows could allow observations from the same star to appear in both training and testing data.

Grouping by star helps reduce this form of data leakage.

### Stage 3: Light-Curve Retrieval and Preprocessing

Kepler long-cadence light curves are retrieved using Lightkurve.

The preprocessing pipeline includes:

1. Removing missing observations.
2. Removing extreme outliers.
3. Identifying the expected transit region.
4. Flattening light curves to reduce long-term trends.
5. Combining usable observation segments.
6. Normalizing flux measurements.

Transit-aware flattening is used to reduce the risk of removing the transit signal during detrending.

### Stage 4: Phase Folding

Each light curve is folded using the orbital period and transit epoch supplied by the TCE catalogue.

Phase folding aligns observations from multiple orbital cycles, allowing repeated patterns to be examined together.

### Stage 5: Dual-View Representation

Two representations are generated for each TCE.

**Global View**

- 2,001 phase bins.
- Covers the complete orbital phase range from -0.5 to +0.5.
- Captures the overall brightness behaviour and possible transit-related patterns.

**Local View**

- 201 phase bins.
- Focuses on the predicted transit region.
- Uses a transit-duration-dependent phase window.
- Provides a more detailed representation of the region surrounding the expected transit.

Both representations retain an occupancy mask indicating which bins contain actual observations and which have been interpolated.

This distinction is important because interpolation can fill gaps in the representation but does not create new astronomical observations.

### Stage 6: Dual-View CNN Classification (Planned)

The proposed deep learning architecture will process the global and local representations through separate CNN branches.

The extracted features will subsequently be combined for binary classification.

The intended architecture is:

```text
             Kepler Light Curve
                     |
              Phase Folding
                     |
             Dual-View Creation
                /        \
               /          \
        Global View     Local View
        2001 bins        201 bins
            |                |
         CNN Branch       CNN Branch
            |                |
       Global Features   Local Features
               \          /
                \        /
              Feature Fusion
                     |
             Classification
                     |
              PC or Negative
```

The architecture is a planned implementation and has not yet been trained or evaluated.

---

## 🧪 Current Development Progress

The project is currently in the dataset preparation and preprocessing validation stage.

| Component | Progress |
|---|---|
| Astronomy fundamentals | Completed |
| DR24 TCE catalogue retrieval | Completed |
| Disposition filtering and binary labels | Completed |
| Group-based dataset splitting | Implemented |
| Kepler light-curve retrieval | Implemented |
| Light-curve cleaning and flattening | Implemented |
| Phase folding | Implemented |
| Global-view generation | Implemented |
| Local-view generation | Implemented |
| Occupancy-mask generation | Implemented |
| Pilot sample inspection | In progress |
| Large-scale dataset preparation | Pending |
| Gradient Boosting baseline | Pending |
| Dual-view CNN development | Pending |
| Model evaluation | Pending |

### Pilot Dataset Experiments

An initial pilot dataset was prepared to test the preprocessing pipeline.

The current pilot contains:

| Category | Number of TCEs |
|---|---:|
| Planet Candidates (PC) | 7 |
| Astrophysical False Positives (AFP) | 1 |
| Non-Transiting Phenomena (NTP) | 4 |
| **Total** | **12** |

The pilot contains 10 unique stars.

These samples are being used to inspect preprocessing behaviour, phase-folded representations, coverage and potential data-quality issues.

The pilot is not intended to be used for meaningful model training or performance claims.

### Sample Inspection

Three representative samples have received additional attention:

| KIC ID | Disposition | Purpose |
|---|---|---|
| 1161345 | PC | Positive sample inspection |
| 5616896 | NTP | Original negative sample; flagged for review |
| 7199037 | NTP | Replacement negative sample; provisional |

The inspection process considers global and local coverage, flux variability and central-versus-baseline behaviour.

These measurements are preliminary quality-screening indicators, not formal transit-depth measurements.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical operations |
| Pandas | Data manipulation |
| Matplotlib | Data visualization |
| Lightkurve | Kepler light-curve retrieval and analysis |
| Astropy | Astronomical data processing |
| Scikit-learn | Dataset splitting and baseline ML models |
| TensorFlow / Keras | Planned CNN implementation |
| Google Colab | Development environment |
| Git & GitHub | Version control and project documentation |

---

## 📂 Planned Repository Structure

```text
Exoplanet-Finder/
│
├── README.md
│
├── notebooks/
│   ├── 01_Astronomy_Fundamentals.ipynb
│   ├── 02_Real_Light_Curve_Retrieval.ipynb
│   ├── 03_Dataset_Preparation.ipynb
│   └── 04_Baseline_Model_Training.ipynb
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── cache/
│
├── models/
│
├── results/
│   ├── plots/
│   └── evaluation/
│
├── requirements.txt
│
└── .gitignore
```

*Note: This is the intended repository structure. Additional scripts, model files and directories will be added as development progresses. Large datasets and temporary cache files will not be committed to GitHub.*

---

## 🚀 Future Development Roadmap

The project will progress through the following milestones:

- [x] Study the fundamentals of transit-based exoplanet detection.
- [x] Retrieve real Kepler TCE catalogue data.
- [x] Prepare binary classification labels.
- [x] Implement group-based dataset splitting.
- [x] Retrieve and preprocess Kepler light curves.
- [x] Generate global and local phase-folded views.
- [ ] Complete pilot dataset quality control.
- [ ] Expand the dataset for model development.
- [ ] Build a Gradient Boosting baseline.
- [ ] Develop the dual-view CNN architecture.
- [ ] Train and validate the CNN.
- [ ] Compare baseline and deep learning performance.
- [ ] Evaluate precision, recall, F1-score, PR-AUC and confusion matrices.
- [ ] Investigate model errors and challenging false-positive cases.
- [ ] Document final results and limitations.

---

## 📊 Evaluation Strategy

Model performance will be evaluated using multiple metrics rather than accuracy alone.

The planned evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Precision-Recall AUC (PR-AUC)

This is particularly important because the original catalogue contains an imbalance between planet candidates and negative dispositions.

The final evaluation will use a held-out test set separated by stellar identity.

No model performance results are claimed at the current development stage.

---

## ⚠️ Limitations and Scientific Considerations

Several considerations are important when interpreting the results:

1. **Planet candidates are not confirmed planets.** The model predicts catalogue dispositions rather than independently verifying planetary existence.
2. **Class imbalance:** The catalogue contains fewer planet candidates than negative examples.
3. **Stellar variability:** Natural variations in stellar brightness can resemble or obscure transit signals.
4. **Instrumental effects:** Kepler observations may contain noise, missing measurements and instrumental trends.
5. **Interpolation:** Missing phase bins may be interpolated for model input, but interpolation must not be mistaken for actual observations.
6. **Long-period signals:** Some TCEs have relatively few observed transit events, making reliable signal characterization difficult.
7. **Generalization:** Performance must be evaluated on stars excluded from model training.

These limitations will be considered throughout dataset preparation and model evaluation.

---

## 👨‍💻 Project Development

This project is being developed as a practical learning and research-oriented AI/ML project, combining astronomy, data science, signal processing and deep learning.

The objective is not only to build a classifier but also to understand the astronomical data and the scientific reasoning behind the preprocessing and modelling decisions.

**Current development environment:** Google Colab  
**Data source:** NASA Kepler Mission  
**Project domain:** Artificial Intelligence, Deep Learning and Astronomy

---

## 📜 Disclaimer

This project is an educational and experimental machine learning initiative. Its predictions should not be treated as scientific confirmation of exoplanet discoveries.

All catalogue labels and astronomical observations are subject to the definitions and limitations of their original sources.

---

⭐ If you find this project interesting, feel free to explore its development and follow its progress!


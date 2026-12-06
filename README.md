# Random Walk-Forward Experiment: PirVision Office Dataset

## Experiment Overview

This experiment implements and evaluates multiple model validation strategies on the **UCI PirVision Fog Presence Detection** dataset to assess the impact of temporal data leakage and compare model performance under proper vs. improper validation schemes.

## Dataset

- **Source**: UCI PirVision Fog Presence Detection
- **Size**: 7,651 samples × 59 columns
- **Features**: 55 PIR (Passive Infrared) sensor readings + Temperature (Temperature_F)
- **Target**: Presence label (binerized: 0 = Absent, 1 = Present)
  - Original labels: 0 (Tidak Hadir), 1 (Hadir), 3 (Hadir)
- **No missing values**, no duplicate rows

## Experiment Setup

| Component | Details |
|-----------|---------|
| **Random State** | 42 |
| **Models Evaluated** | KNN, SVM-RBF, Random Forest |
| **Preprocessing** | StandardScaler inside Pipeline (anti-leakage) |
| **Grid Search** | Mini-grid tuning with 3-fold CV on training data only |
| **Scoring Metric** | Macro F1-score |

## Validation Scenarios (Splits)

Four validation strategies were tested, each with both **Random** and **Chronological** (time-series) split variants:

| Scenario | Description | Train Ratio |
|----------|-------------|-------------|
| **S0** | Simple split: 77:23 | 77% train / 23% test |
| **S1** | Simple split: 50:50 | 50% train / 50% test |
| **S2** | 5-Fold Cross Validation | - |
| **S3** | Walk-Forward (Expanding Window) | 3 expanding windows |

### Key Design

- **S3 (Walk-Forward)** simulates real-time deployment where training data expands over time and test data always follows training data chronologically.
- Random splits shuffle data, which causes **temporal data leakage** for time-series sensor data.

## Key Findings

### [RQ1] Impact of Validation Schema (Random vs Chrono)

| Metric | Pooled Random | Pooled Chrono | Delta |
|--------|--------------|---------------|-------|
| **Mean F1** | 0.9856 | 0.8928 | **+0.0928** (overly optimistic) |

- Random splits produce **significantly inflated F1 scores** due to temporal data leakage from autocorrelated sensor data.
- The gap between Random and Chrono is consistent across all split ratios:
  - **S0 (77:23)**: Chrono=0.7681 | Random=0.9867
  - **S1 (50:50)**: Chrono=0.9026 | Random=0.9852
- **Conclusion**: Random schema must NOT be used for claims about real-time deployment performance.

### [RQ2] Model Comparison on Chrono Schema (Unbiased Evaluation)

| Model | F1 Mean | Std Dev | Generalization Gap |
|-------|---------|---------|-------------------|
| **KNN** | 0.8962 | 0.1147 | 0.0881 |
| **RF** | 0.9200 | 0.1069 | 0.0797 |
| **SVM-RBF** | 0.8623 | 0.1295 | 0.1146 |

**Stability & Generalization Analysis**:
- **RF** has the highest F1 (0.92), lowest std (0.1069), and smallest gap (0.0797) → **most robust choice**
- **SVM** has stable margins and smallest std, good for gradual fluctuations
- **KNN** is sensitive to local density and high-dimensional data

**Recommendation**: Use **SVM or RF** with **S3-Chrono** validation for deployment, as this scheme best represents real-world concept drift and expanding window scenarios.

## Generated Outputs

- `experiment_results.csv` - Detailed per-split, per-model results
- `fig_bar_f1.png` - Grouped bar chart comparing F1 scores across scenarios and models
- `fig_s3_indices.png` - Walk-Forward split index visualization (train/test ranges)

## Recommendations for Real-World Deployment

1. **Always use time-series-aware validation** (Walk-Forward/Expanding Window) for sensor/data with temporal dependencies
2. **Never report performance based on random train/test splits** for time-series data — it overestimates performance due to autocorrelation
3. **Random Forest** offers the best balance of performance and stability under proper validation
4. **Support Vector Machines** are a strong alternative with excellent stability characteristics
5. For the PirVision use case, validate using **S3-Chrono** (3-expanding-window) to get realistic performance estimates

## How to Reproduce

1. Ensure `pirvision_office_dataset1.csv` is available in the working directory
2. Run the Jupyter notebook `Untitled4_(1) (1).ipynb` sequentially from cell 1 to cell 9
3. Results will be saved to `experiment_results.csv` and visualizations to PNG files

## References

- Dataset: PirVision Fog Presence Detection (UCI)
- Validation methodologies: Walk-Forward Validation, TimeSeriesSplit, Repeated Stratified K-Fold
- Metrics: Macro F1-score, Balanced Accuracy, Generalization Gap (train F1 - test F1)
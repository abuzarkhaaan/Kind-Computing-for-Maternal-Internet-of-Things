# KIND Edge Computing for Maternal IoT

Edge-based decision-support framework for maternal health monitoring using the **KIND** (Kindness-Informed Need Detection) model. Classifies physiological risk, screens for psychological distress, models need-fulfilment, and detects care opportunities on resource-constrained edge devices.

> **Note:** Full datasets, trained model weights, and additional code will be made publicly available upon paper acceptance.

---

## Repository layout

```
configs/       Hyperparameter configs for each classifier
notebooks/     Exploratory notebook (kind_edge.ipynb)
results/       Pre-computed benchmark CSVs
tests/         Unit tests for KOD state machine and matching constraints
preprocess.py  Data cleaning and train/val/test splits
```

---

## Key results

**Physiological risk classifier** (ordinal network + temperature scaling):

| Model | Bal-acc | Macro-F1 | High-risk recall | AUROC |
|---|---|---|---|---|
| Ordinal Net (cal.) | **0.882** | **0.883** | **0.907** | **0.961** |
| XGBoost | 0.851 | 0.853 | 0.882 | 0.948 |
| Random Forest | 0.831 | 0.828 | 0.858 | 0.932 |

**Opportunity detection** (KOD vs. baselines):

| Method | Detection rate | False rate | Macro-F1 |
|---|---|---|---|
| **Opportunity Detector** | **0.854** | **0.068** | **0.782** |
| Risk-threshold baseline | 0.521 | 0.286 | 0.413 |
| Rule-based baseline | 0.688 | 0.195 | 0.564 |

---

## Setup

```bash
conda env create -f environment.yml && conda activate kind-edge
# or: pip install -r requirements.txt
```

Place raw CSVs/JSON under `data/` matching the paths in `preprocess.py`, then:

```bash
python preprocess.py
pytest tests/
```

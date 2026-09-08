# Predictive Maintenance: Failure-Type Classification

Predicting **which type of failure** a machine is heading toward from industrial sensor data (temperature, rotational speed, torque, tool wear) — not just a binary "will it fail" alert, but a specific failure mode a maintenance team can act on.

## Problem

Unplanned downtime is one of the costliest failure modes in manufacturing. This project trains and compares three classifiers on the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI Machine Learning Repository, 10,000 records) to predict the specific failure type from live process sensor readings: **No Failure, Tool Wear (TWF), Heat Dissipation (HDF), Power (PWF), Overstrain (OSF), or Random (RNF)**.

Knowing *which* failure is likely is more actionable for a maintenance team than a plain failure/no-failure flag — it tells a technician what to check first, rather than just that something might be wrong.

**A note on target leakage:** the dataset's overall `machine_failure` flag (1 whenever *any* failure occurred) is deliberately excluded from the feature set. Including it would let a model trivially separate "no failure" from "some failure" without ever learning to distinguish *which* failure type — which is the actual task here. An earlier version of this project included it by mistake and reported inflated results; the corrected numbers below reflect the fix.

## Approach

Three models are trained on an identical stratified train/test split, using SMOTE to address the severe class imbalance (some failure types have fewer than 20 examples in the full 10,000-row dataset) and three engineered features (`power` = speed × torque, `temperature_difference` = process − air temperature, `tool_strain` = torque x tool_wear):

| Model | Framework | Imbalance Strategy |
|---|---|---|
| Random Forest | scikit-learn | SMOTE (oversampling) |
| Feed-forward NN | PyTorch | SMOTE (oversampling) |
| Feed-forward NN | TensorFlow / Keras | SMOTE (oversampling) |

## Results

| Model | Accuracy | Macro Recall | ROC-AUC (OvR) |
|---|---|---|---|
| Random Forest (SMOTE) | **97.40%** | 68.3% | 87.87% |
| PyTorch NN (SMOTE) | 92.50% | 73.5% | **92.84%** |
| **TensorFlow NN (SMOTE)** | 94.05% | **75.6%** | 92.27% |

**TensorFlow NN (SMOTE) is the recommended and deployed model.** Random Forest posts the highest raw accuracy, but that's misleading here: accuracy is dominated by the large "No Failure" class, and Random Forest has the *worst* macro recall and ROC-AUC of the three — meaning it's the weakest at actually telling failure types apart. TensorFlow wins on macro recall (best at correctly identifying real failure types across all classes) and is essentially tied with PyTorch for the best ROC-AUC, making it the strongest overall choice rather than the one with the best-looking headline number.

**Known limitation:** RNF (Random Failure) is effectively undetectable by all three models — this is expected, not a bug. AI4I defines RNF as failures with no discernible sensor pattern by design, and only a handful of RNF examples exist in the test set. No amount of tuning meaningfully recovers this class; it's a property of the dataset and the failure mode itself, not a modeling shortfall.

See the notebook's Conclusion for the full reasoning behind the model choice and the imbalance-handling approach.

## Model Serving API

The `api/` folder wraps the TensorFlow NN model in a small FastAPI service with a `/predict` endpoint, returning the predicted failure type (not just a binary flag), so it can be called from a maintenance dashboard or alerting system rather than only run inside a notebook. See [`api/README.md`](api/README.md) for setup and usage.

## Project Structure

```
.
├── AI4I_2020_Predictive_Maintenance.ipynb   # Main notebook: EDA, modeling, evaluation
├── api/                                     # FastAPI serving layer for the trained model
│   ├── app.py
│   ├── Dockerfile
│   ├── requirements.txt
│   └── README.md
├── data/
│   └── ai4i2020.csv                         # Dataset (not included — see Setup)
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <your-repo-url>
cd <your-repo>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Dataset:** download `ai4i2020.csv` from the [UCI repository page](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) and place it at `data/ai4i2020.csv`.

**Run:**
```bash
jupyter notebook AI4I_2020_Predictive_Maintenance.ipynb
```

## Dataset Citation

Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C

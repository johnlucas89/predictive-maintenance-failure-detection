# Predictive Maintenance: Machine Failure Detection

Predicting machine failure from industrial sensor data (temperature, rotational speed, torque, tool wear), with a focus on the metric that actually matters operationally — **catching failures**, not raw accuracy.

## Problem

Unplanned downtime is one of the costliest failure modes in manufacturing. This project trains and compares three classifiers on the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI Machine Learning Repository, 10,000 records) to predict whether a machine will fail based on live process sensor readings.

Failures are rare (~3.4% of records). A model that always predicts "no failure" scores ~97% accuracy while catching zero real failures — so this project treats **recall on the failure class** as the primary success metric, not accuracy.

## Approach

Four model/strategy combinations are trained and compared on an identical stratified train/test split, using two engineered features (`power` = speed × torque, `temperature_difference` = process − air temperature) alongside the raw sensor readings:

| Model | Framework | Imbalance Strategy |
|---|---|---|
| Random Forest | scikit-learn | SMOTE (oversampling) |
| Feed-forward NN | PyTorch | SMOTE (oversampling) |
| Feed-forward NN | TensorFlow / Keras | Class weighting |
| Feed-forward NN | TensorFlow / Keras | SMOTE (oversampling) |

Comparing two imbalance-handling strategies (not just architectures) answers a more useful question than picking one model: does oversampling or class weighting work better, and does that answer even hold constant across architectures? (It doesn't, consistently — see the notebook's Section 10 note.)

A secondary Random Forest also predicts *which* failure mode occurred (tool wear, heat dissipation, power, overstrain, or random failure) — useful for maintenance triage, not just a failure/no-failure alert.

## Results

| Model | Recall | ROC-AUC | Precision (@0.5) |
|---|---|---|---|
| Random Forest (SMOTE) | 83.8% | 0.9777 | 0.60 |
| **PyTorch NN (SMOTE)** | **92.6%** | **0.9845** | 0.38 |
| Keras (Weighted) | 94.1% | 0.9690 | 0.27 |
| Keras (SMOTE) | 85.3% | 0.9823 | 0.40 |

**PyTorch NN (SMOTE), served at a tuned decision threshold of 0.6, is the recommended model** — not the one with the single highest recall figure. It has the highest and most stable ROC-AUC across repeated runs, meaning it ranks failures above non-failures better than any alternative regardless of threshold. At threshold 0.6 it achieves 86.8% recall at 39.9% precision — the best precision/recall balance found in the notebook's threshold analysis, and a meaningfully lower false-alarm rate than the untuned 0.5 default while still catching the large majority of real failures.

Keras (Weighted) posts higher raw recall in some runs, but with substantially worse precision and a less stable ROC-AUC — in a real deployment, a model that floods operators with false alarms gets ignored, so overall ranking quality and a deliberately chosen operating point were prioritized over the single highest recall number.

See the notebook's Conclusion (Section 12) for the full reasoning, including the precision-recall trade-off analysis behind the threshold choice and next steps for a production version (cost-matrix-tuned threshold, time-based validation, model drift monitoring).

## Model Serving API

The `api/` folder wraps the recommended PyTorch model in a small FastAPI service with a `/predict` endpoint, served at the tuned 0.6 decision threshold, so it can be called from a dashboard or alerting system rather than only run inside a notebook. See [`api/README.md`](api/README.md) for setup and usage.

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

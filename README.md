🧠 Personality Prediction using Ensemble Learning + Latent Regimes
---
📌 Overview

This project tackles a personality classification problem using structured behavioral data.
The goal is to predict whether an individual belongs to a specific personality class (e.g., Introvert vs Extrovert) based on social behavior signals.
---

Instead of relying purely on model complexity, this project emphasizes:

- Feature engineering grounded in behavioral psychology
- Latent structure discovery using Gaussian Mixture Models (GMM)
- Advanced ensemble learning with calibration

---
## 🚀 Key Highlights: 
- Extensive behavioral feature engineering
- Latent regime modeling via Gaussian Mixture Models
- Multiple ML models (linear, tree-based, boosting)
- eighted ensemble based on cross-validated performance
- Isotonic regression calibration for probability refinement
- Fully reproducible Stratified K-Fold Cross Validation
- Experiment tracking with MLflow

---

## Feature Engineering:

Raw behavioral features:

- Time_spent_Alone
- Stage_fear
- Social_event_attendance
- Going_outside
- Drained_after_socializing
- Friends_circle_size
- Post_frequency

---

## Engineered Features

I transformed raw inputs into meaningful psychological signals:

- Social Energy → engagement vs isolation
- Social Fatigue → cost of interaction
- Confidence → fear-adjusted participation
- Isolation Ratio → indoor vs outdoor bias
- Network Strength → social reach
- Extroversion Proxy → activity × connections
- Contradiction Score → social but drained

---

## Nonlinear transforms:

- log(), sqrt() to stabilize distributions

---

## Latent Regime Modeling

I used a Gaussian Mixture Model to uncover hidden behavioral patterns.

Extracted features:

- Regime labels
- Regime probabilities
- Entropy (uncertainty)
- Log-likelihood (fit quality)
- Mahalanobis distance

This allows the model to learn behavioral archetypes, not just raw signals.

---

## Models Used
- Logistic Regression
- Random Forest
- Support Vector Machine
- Gaussian Naive Bayes
- LightGBM
- XGBoost
- CatBoost

---
## Ensembling Strategy

I built a Weighted Isotonic Ensemble:

- Step 1: Out-of-Fold Predictions: Generated using Stratified K-Fold CV
- Step 2: Model Weighting: Based on weighted F1 score
- Step 3: Weighted Averaging (Combines model probabilities)
- Step 4: Calibration -Uses Isotonic regression; Improves probability reliability

---

## Evaluation Metrics:
- AUC (ROC)
- Precision
- Recall
- F1 Score
- Confusion Matrix (per fold + aggregated)

---

## Experiment Tracking

All experiments are logged using MLflow, including:

- Metrics
- Confusion matrices
- Model artifacts


--- 

## Installation
```bash
pip install numpy pandas scikit-learn lightgbm xgboost catboost mlflow seaborn matplotlib
```

---

## Usage
Train + Evaluate
```python
ensemble = weightedIsotonicEnsemble(models=models)
ensemble.fit(X, y)
```

Predict
```python
preds = ensemble.predict(X_test)
```

Submission
```python
submission = pd.DataFrame({
    "id": test_ids,
    "Personality": preds.map(personality_map)
})
```
---

## Important Notes
- Ensure no data leakage:
- GMM must be fitted inside CV folds
- Scaling must be fold-specific
- Maintain feature consistency between train and test
- Align rows correctly when generating submissions

---

## Future Improvements
- Hyperparameter tuning with Optuna
- Stacking with meta-learners
- SHAP interpretability
- Threshold optimization for recall/precision tradeoff
- Deployment as API

---

## Key Insight

The biggest performance gains came not from model complexity,
but from feature engineering and latent structure discovery.

---

## License

MIT License

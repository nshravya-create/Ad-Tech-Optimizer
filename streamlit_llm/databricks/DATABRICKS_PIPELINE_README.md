# 🧱 Databricks & MLflow Unity Catalog Architecture

This document details the data engineering, machine learning lifecycle, catalog management, and model serving pipeline built inside **Databricks** for the **Ad-Tech Optimizer Dashboard**.

---

## 1. Overview & Databricks Architecture

The backend pipeline leverages **Databricks Lakehouse** to process raw synthetic ad click data from AWS S3, execute ETL transformations, train predictive machine learning models, and register models into **Databricks Unity Catalog** for real-time inference serving via the Streamlit frontend.

```mermaid
flowchart LR
    A[AWS S3 Raw Storage] -->|Auto Loader / PySpark| B[Databricks Delta Lake]
    B -->|Feature Engineering| C[Databricks ML Runtime / PySpark ML]
    C -->|Experiment Tracking| D[MLflow Tracking Server]
    D -->|Model Registration| E[Databricks Unity Catalog]
    E -->|REST API / SDK Inference| F[Streamlit Dashboard]
```

---

## 2. Lakehouse Medallion Pipeline (Delta Lake)

1. **Bronze Layer (`raw_ad_clicks`)**:
   - Ingests raw CSV/JSON ad event streams from AWS S3 using Databricks Auto Loader.
   - Preserves raw schema and appends ingestion metadata timestamps.

2. **Silver Layer (`cleaned_ad_metrics`)**:
   - Data cleaning, null imputation, deduplication, and schema validation (`data_quality.py`).
   - Calculates derived business metrics: `CTR`, `CPC`, `CPA`, `ROAS`.

3. **Gold Layer (`gold_ad_performance_features`)**:
   - Aggregates performance by `platform`, `ad_unit`, `geo_location`, and `demographic_segment`.
   - Generates ML feature tables ready for model training.

---

## 3. Machine Learning Models & Training Pipeline

We train multiple ML models in Databricks using **PySpark ML / XGBoost / LightGBM** and log experiments using **MLflow**:

### A. Regression Models
- **Target Variables**: `ROAS` (Return on Ad Spend), `CTR` (Click-Through Rate).
- **Evaluation Metrics**: `RMSE`, `MAE`, `R2 Score`.

### B. Classification Model
- **Target Variable**: `high_performer` (Binary: `1` if ROAS > 2.5 and CTR > 2.0%, else `0`).
- **Evaluation Metrics**: `ROC-AUC`, `F1-Score`, `Precision`, `Recall`.

---

## 4. MLflow Unity Catalog (UC) Integration

Models are tracked and registered under Databricks Unity Catalog namespace:

- **Catalog**: `main` (or project custom catalog)
- **Schema**: `adtech_ml`
- **Registered Model Names**:
  - `main.adtech_ml.ad_roas_predictor`
  - `main.adtech_ml.ad_high_performer_classifier`

### Model Staging & Aliasing
- **Aliases**: `@champion` (Production model used for live inferences in dashboard), `@candidate` (Staging model under evaluation).

---

## 5. Dashboard Integration & Authentication

The Streamlit dashboard connects securely to Databricks using the `databricks-sdk` and `mlflow` client:

```python
import mlflow

# Configure Databricks MLflow Unity Catalog URIs
mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

# Load Production Champion Model from Unity Catalog
model_uri = "models:/main.adtech_ml.ad_high_performer_classifier@champion"
model = mlflow.pyfunc.load_model(model_uri)

# Run Inference
predictions = model.predict(input_dataframe)
```

### Environment Credentials (`.env`)
```env
DATABRICKS_HOST=https://<your-workspace-id>.cloud.databricks.com/
DATABRICKS_TOKEN=<your-personal-access-token-or-pat>
```

---

## 6. Verification & Health Check

To test the Databricks MLflow connection from your local environment or server:

```bash
python utils/test_mlflow.py
```

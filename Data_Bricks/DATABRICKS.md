# Databricks & Machine Learning Pipeline

Data processing, Medallion ETL architecture, and machine learning pipeline files for the Ad-Tech Optimizer Platform.

---

## Medallion Data Flow


[Raw Event Logs] (2.5M Click Log Events)
       │
       ▼
[Bronze Layer] (s3://adtech-optimizer-data/bronze/)
       │ PySpark Streaming Ingestion & Schema Enforcement
       ▼
[Silver Layer] (s3://adtech-optimizer-data/silver/)
       │ PySpark Cleaning, Deduplication & Platform Sanitization
       ▼
[Gold Layer]   (s3://adtech-optimizer-data/gold/fact_ad_performance/)
       │ Partitioned Snappy Parquet Aggregations
       ▼
[MLflow Unity Catalog Model Registry]


---

## Databricks Pipeline Layers

1. Synthetic Data Generation (`raw_synthetic_ad_click_data.py`):
   
   - Generates 2,500,000 raw click log events across 50,000 unique users.
   - Maps user demographic age/gender to product categories (Electronics, Fashion, Food, Gaming, Health, Travel).

2. Bronze Layer (`databricks/Bronze_layer/`):
   
   - Ingests raw click streams into AWS S3 Bronze bucket with StructType schema validation.

3. Silver Layer (`databricks/Silver_layer/`):
   
   - Performs data cleaning, deduplication, and platform name sanitization (`google`, `facebook`, `instagram`, `others`).

4. Gold Layer (`databricks/Gold_layer/`):
   
   - Aggregates logs by `(Ad_Reference_ID, Date, Hour, Category, Device, Format, Location)`.
   - Computes `total_ad_spend`, `total_revenue`, `roas`, and `profit_margin`.
   - Exports partitioned Snappy Parquet files to AWS S3 (`gold/fact_ad_performance/year=2026/month=8/day=2/`).

---

## Machine Learning Modeling (`databricks/ML_Modeling_layer/`)

### 7 Baseline Target Models Trained (`02_Baseline_Models.py`):

1. CTR (Regression)
2. ROAS (Regression)
3. Conversion Rate (Regression)
4. High Performance (Binary Classification)
5. DED Score (Regression)
6. Ad Lifecycle Stage (Multi-class Classification)
7. Cost Efficiency Score (Regression)

### Production Models Served Live in App:

- ROAS Model (XGBoost Regressor) ➔ Forecasts Return on Ad Spend (`1.10x` to `4.80x`).
- CTR Model (XGBoost Regressor) ➔ Forecasts Click-Through Rates.
- Conversion Rate Model (XGBoost Regressor/Classifier) ➔ Forecasts purchase probability.
- High Performance Classifier (XGBoost Classifier)* ➔ Classifies campaign profitability (`Class 1` vs `Class 0`) to trigger " Approve Campaign (High Performance)" vs " Hold Campaign (Underperforming)" status boxes on Page 2.

### Features & Registry:

- 8 Input Features: `ad_category_encoded`, `ad_device_encoded`, `ad_type_encoded`, `ad_location_encoded`, `cost_per_click`, `ad_video_length`, `category_age_affinity`, `avg_ded_score`.

- Registry: Models logged via `mlflow.xgboost.log_model()` and registered in Databricks Unity Catalog MLflow Registry (`models:/adtech_catalog.default.roas_prediction_model/Production`).

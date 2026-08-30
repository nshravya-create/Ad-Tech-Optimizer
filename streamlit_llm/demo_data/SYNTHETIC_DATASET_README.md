# Ad-Tech Optimizer - Synthetic Dataset

**Comprehensive synthetic dataset for ad performance analytics and data pipeline development**

---

## Overview

This repository contains two synthetic datasets designed to simulate a realistic ad-tech ecosystem with intentional data quality issues. The datasets are calibrated to industry standards and include various data integrity anomalies to test and validate data engineering pipelines.

## Dataset Characteristics

 Feature  			Specification 

 **Total Records** 	    	~2.5 million click events + 10,500 ad catalog entries
 **Data Volume**  	    	~250 MB (compressed) 
 **Time Period**  	    	Q1 2026 (90 days) 
 **Anomaly Rate**  	    	5-15% injected data quality issues 
 **Referential Integrity**  	85% match rate between clicks and catalog 
 **CTR Range**  	    	2.5% - 4.5% (industry standard) 



## Dataset Files

 File Name  		              Format   Size     Description 

 `ad_catalog_raw.csv`  		      CSV     ~550 KB   Ad metadata catalog (10,500 rows) 
 `raw_synthetic_ad_click_data.csv`    CSV     ~250 MB   User click events (2,505,000 rows) 
 `valid_ad_ids.txt`    		      TXT     ~108 KB   Master list of unique ad IDs (10,000) 


## Data Dictionary

### 1. Ad Catalog (`ad_catalog_raw.csv`)

 Column-Name  		Data-Type  	Description  								Anomalies Present 

 `Ad_Reference_ID` 	String  	Unique ad identifier (format: AD_######)    				No 
 `Ad_Category`  	String  	Product category (Electronics, Fashion, Travel, Health, Gaming, Food)  Case variations, typos, corrupted values 
 `Ad_Device`  		String  	Target device (Desktop, Mobile, Tablet, All-Devices)  		       Misspellings, whitespace, nulls 
 `Ad_Location`  	String  	Target location (Indian states)  				       Trailing spaces 
 `Cost_Per_Click`  	Float/String  	Cost per click in USD  						       $ prefix, negative values (-$1.50)
 `Ad_Type`  		String  	Ad format (Video, Image, Text, Carousel)     			       Case variations, typos, nulls 
 `ad_video_length`  	Float/String  	Video duration in seconds    				               '45s' string format, non-video with length >0 

**Injected Anomalies:**

Category typos: `'Eletronics'`, `'Corrupted_Category'` (5% of rows)
Device: `'moble'`, leading/trailing spaces, nulls (~8.4%)
CPC: `$` prefix (~10%), negative values (~3.5%)
Ad Type: `'video'` lowercase, `'Vedeo'`, `'Carusel'`, nulls (~1%)
Video length: `'45s'` string format (~4.3%)

---

### 2. Click Events (`raw_synthetic_ad_click_data.csv`)

 Column Name  		Data-Type  Description 				 	Anomalies Present 

 `User_ID`  		String     UUID v4 user identifier 	 		 No 
 `Click_Timestamp` 	String     Event timestamp (multiple formats) 		 Slash format, future dates (2035) 
 `Ad_Reference_ID` 	String     Reference to catalog (85% match rate) 	 Unmatched IDs (CLK_######) 
 `Ad_Type`  		String     Ad format (Video, Image, Text) 		 Nulls (~16.6%) 
 `Watch_Duration`  	Float      Time spent (seconds) 			 Negative (-12.5), extreme (999999) 
 `user_age` 		Integer    User age (18-65) 				 Negative (-1), extreme (125) 
 `device` 		String     Device used (Desktop, Mobile, Tablet) 	 Typos, nulls (~16.7%) 
 `platform_source`  	String     Source platform (facebook, instagram) 	 Typos (`gogle`, `facebok`) 
 `user_clicked` 	Integer    Click indicator (0 or 1) 			 No 

**Injected Anomalies:**

Timestamps: Slash format (`%d/%m/%Y %H:%M`), future dates (`2035-12-25`)
Watch Duration: `-12.5` (every 2500th row), `999999` (every 5000th row)
Age: `-1` (every 3500th row), `125` (every 6000th row)
Device: `'moble'`, `'DESKTOP'`, empty strings, nulls
Platform: `'gogle'`, `'facebok'` typos
Duplicates: 5,000 exact duplicate rows

---

## Data Generation Process

### Generation Logic

1. **Ad Catalog** (10,000 base rows):
   - Category-based CPC pricing (industry aligned)
   - Realistic ad type distribution
   - Intentional data quality issues

2. **Click Events** (2.5M rows):
   - User demographic affinity matrix (age × category)
   - 85% referential integrity with catalog
   - CTR calibrated to 2.5-4.5% (industry standard)
   - Watch duration correlates with affinity scores

### Demographic Affinity Matrix

 Age-Group  Top Categories  			Affinity Score 

 18-24      Gaming, Electronics, Fashion  	0.65 - 0.85 
 25-34      Electronics, Fashion, Travel  	0.65 - 0.85 
 35-49      Health, Travel, Electronics   	0.65 - 0.80 
 50+        Health, Food, Travel          	0.65 - 0.90 


## Data Quality Framework

We provide a comprehensive data quality framework with:

### 1. **Quality Checks** (`data_quality.py`)
- Schema validation
- Null/missing value detection
- Duplicate identification
- Range/domain checks
- Referential integrity validation
- Anomaly detection

### 2. **Quality Rules** (`data_quality_rules.yaml`)
- Configurable quality thresholds
- Severity levels (critical/high/medium/low)
- Automated actions (fail/alert/fix/log)
- Data freshness monitoring

### Sample Quality Report Output:
```json
{
  "catalog": {
    "total_rows": 10500,
    "duplicate_rows": 16,
    "cpc_negative": 364,
    "unknown_categories": 2
  },
  "clicks": {
    "total_rows": 2505000,
    "duplicate_rows": 5000,
    "match_rate": 3.16%,
    "age_anomaly_-1": 656,
    "watch_duration_extreme": 502
  }
}
```

---

## Getting Started

### 1. **Prerequisites**
```bash
Python 3.8+
pip install pandas numpy
```

### 2. **Generate Data**
```bash
# Step 1: Generate ad catalog
python ad_catalog_raw.py

# Step 2: Generate click events
python raw_synthetic_ad_click_data.py
```

### 3. **Run Quality Checks**
```bash
python data_quality.py
```

### 4. **Verify Outputs**
```bash
# Check file sizes
ls -lh *.csv

# Preview data
head -n 5 ad_catalog_raw.csv
head -n 5 raw_synthetic_ad_click_data.csv
```

---

## Use Cases

### 1. **Data Pipeline Development**
- Test ETL/ELT processes
- Validate data cleaning logic
- Practice data transformation

### 2. **Analytics & BI**
- Build ad performance dashboards
- Calculate metrics (CTR, CPC, ROAS)
- Segment analysis by category/device/age

### 3. **Machine Learning**
- Click prediction modeling
- User segmentation
- Anomaly detection

### 4. **Data Quality Engineering**
- Practice data validation
- Implement monitoring alerts
- Test data recovery strategies

---

## Key Metrics (Expected Ranges)

  Metric 		 Expected Value  Calculation 

 **Total Clicks**  	 62,500 - 112,500  2.5% - 4.5% of 2.5M 
 **Unique Users**  	 50,000  Fixed 
 **Match Rate (rows)**   ~85%  2,125,000 matched rows 
 **Avg Watch Duration**  15-45s Video ads only 
 **Age Distribution**  	 18-65  Uniform 
 **Device Distribution**  ~33% each  Desktop/Mobile/Tablet 

---

## Schema Evolution

### Bronze Layer (Raw)
```
adtech_catalog.bronze.ad_metadata_catalog
adtech_catalog.bronze.ad_click_logs
```

### Silver Layer (Cleaned)
```
adtech_catalog.silver.conformed_ad_catalog
adtech_catalog.silver.conformed_user_clicks
```

### Gold Layer (Analytics)
```
adtech_catalog.gold.fact_ad_performance
adtech_catalog.gold.dim_ad_metadata
adtech_catalog.gold.dim_user_segments
```

---

## Customization Options

### Modify Generation Parameters:
```python
# In ad_catalog_raw.py
n_ads = 10000  # Increase for larger catalog

# In raw_synthetic_ad_click_data.py
n_rows = 2500000  # Adjust click volume
n_unique_users = 50000  # Change user pool size
match_rate = 0.85  # Modify referential integrity
```

### Adjust Anomaly Injection:
```python
# Inject additional anomalies
if i % YOUR_FREQUENCY == 0:
    # Add custom corruption
    pass
```

---

## Testing the Pipeline

### Sample Queries

**1. Top Performing Categories**
```sql
SELECT 
    ad_category,
    SUM(user_clicked) AS total_clicks,
    COUNT(*) AS total_impressions,
    SUM(user_clicked)/COUNT(*) AS ctr
FROM ad_click_logs
LEFT JOIN ad_metadata_catalog
    ON ad_click_logs.ad_reference_id = ad_metadata_catalog.ad_reference_id
GROUP BY ad_category
ORDER BY ctr DESC;
```

**2. Age Group Engagement**
```sql
SELECT 
    CASE 
        WHEN user_age BETWEEN 18 AND 24 THEN '18-24'
        WHEN user_age BETWEEN 25 AND 34 THEN '25-34'
        WHEN user_age BETWEEN 35 AND 49 THEN '35-49'
        ELSE '50+'
    END AS age_group,
    AVG(watch_duration) AS avg_watch_time,
    SUM(user_clicked) AS total_clicks
FROM ad_click_logs
GROUP BY age_group;
```

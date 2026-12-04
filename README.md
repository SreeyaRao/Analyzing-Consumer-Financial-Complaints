# CFPB Consumer Financial Complaints Analysis & Prediction using Machine Learning

Analyzing consumer financial complaints using statistical analysis, data visualization, and supervised machine learning to investigate complaint volumes and predict untimely company responses.

## Overview

This project analyzes consumer complaints submitted to the **Consumer Financial Protection Bureau (CFPB)** to investigate the relationship between product–issue complaint volumes and company response timeliness.

Using the CFPB Consumer Complaint Database, the project performs large-scale data preprocessing, exploratory data analysis (EDA), statistical analysis, and machine learning to identify patterns in consumer complaints and predict whether a complaint will receive an untimely company response.

The analysis includes product and issue distributions, monthly complaint trends, company response patterns, and the relationship between complaint volumes and response timeliness.

Three machine learning algorithms—**Logistic Regression, Random Forest, and Histogram Gradient Boosting**—are implemented and evaluated using a temporal train-validation-test split. Logistic Regression achieves the best validation PR-AUC, while Gradient Boosting achieves a test PR-AUC of **0.3890** and ROC-AUC of **0.9885**.

---

## Highlights

- Analyzed **18.7 million+ consumer complaint records** from the CFPB database.
- Conducted large-scale data cleaning, preprocessing, and exploratory data analysis.
- Investigated complaint distributions across financial products, issues, and companies.
- Analyzed monthly complaint volumes and company response timeliness.
- Applied Spearman correlation and bootstrap confidence intervals to investigate associations.
- Built and compared Logistic Regression, Random Forest, and Histogram Gradient Boosting models.
- Implemented temporal train-validation-test splitting to prevent data leakage.
- Achieved **0.389 PR-AUC and 0.9885 ROC-AUC** with Histogram Gradient Boosting.
- Evaluated model performance using PR-AUC, ROC-AUC, Brier Score, Precision, Recall, and Lift@5%.
- Performed feature importance analysis and ablation experiments to understand the contribution of complaint volume.

---
## Dataset

The project uses the **Consumer Complaint Database** provided by the Consumer Financial Protection Bureau (CFPB).

**Dataset Source:** https://www.consumerfinance.gov/data-research/consumer-complaints/

The dataset contains consumer complaints submitted about financial products and services, including information about the companies involved, complaint issues, submission channels, and response timeliness.

### Dataset Scope

- Total records analyzed: **18,699,649**
- Date range: December 1, 2011 – October 27, 2026
- Duplicate records: Removed during preprocessing
- Consumer narratives: Not included in this analysis

### Features

The analysis uses the following attributes where available:

- Complaint ID
- Date Received
- Product
- Sub-product
- Issue
- Sub-issue
- Company
- State
- Tags
- Consumer Consent Provided
- Submitted Via
- Timely Response?

Additional company response fields are used for descriptive analysis only and are excluded from machine learning to prevent target leakage.

### Target Variable

The machine learning task is formulated as a binary classification problem:

- **Untimely Response (1):** Company response recorded as "No" under the Timely Response? field.
- **Timely Response (0):** Company response recorded as "Yes" under the Timely Response? field.

Records with unknown response timeliness are excluded from model training and evaluation.

---

## Project Workflow

### 1. Data Loading and Preprocessing

- Loaded the CFPB complaint dataset using Pandas.
- Selected relevant columns required for the analysis.
- Standardized column names.
- Converted categorical variables into appropriate data types.
- Removed duplicate records.
- Handled missing product and issue values.
- Prepared date and response-timeliness fields for further analysis.

### 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand complaint patterns and distributions.

- Analyzed complaint distributions across financial products.
- Identified the most frequently reported issues.
- Examined monthly complaint volumes.
- Visualized changes in untimely response rates over time.
- Analyzed recorded company response outcomes.
- Created product–issue heatmaps.
- Examined complaint distributions across companies.

### 3. Statistical Analysis

Investigated the relationship between complaint volume and company response timeliness.

- Calculated the percentage of untimely responses.
- Compared the highest-volume product–issue groups.
- Applied Spearman's rank correlation to measure the association between complaint volume and untimely response rates.
- Used Wilson score intervals to account for uncertainty in response rates.
- Applied bootstrap confidence intervals.
- Conducted threshold sensitivity analysis using minimum known response counts of 500, 1,000, and 5,000.

### 4. Feature Engineering

Prepared the dataset for machine learning.

- Created a binary target variable for untimely responses.
- Applied temporal train-validation-test splitting:
  - 60% Training
  - 20% Validation
  - 20% Testing
- Grouped rare categorical values into an "Other" category.
- Created complaint volume features:
  - Log product–issue group volume
  - Log company volume
  - Log issue volume
- Extracted calendar features such as month and day of the week.
- Calculated historical product–issue untimely response rates using training-period data only.

### 5. Model Training

Implemented and compared three supervised machine learning algorithms:

- **Logistic Regression:** One-hot encoded categorical variables with L2 regularization.
- **Random Forest:** Ensemble learning using multiple decision trees.
- **Histogram Gradient Boosting:** Gradient boosting with native categorical feature handling, early stopping, and L2 regularization.

Additionally, two baseline approaches were implemented:

- Volume-only prediction rule.
- Historical product–issue untimely response rate.

### 6. Model Evaluation

Models were evaluated using metrics appropriate for an imbalanced classification problem.

- Precision-Recall AUC (PR-AUC)
- ROC-AUC Score
- Brier Score
- Precision
- Recall
- Lift@5%
- Bootstrap confidence intervals

PR-AUC was used as the primary evaluation metric because untimely responses represent a very small proportion of the dataset.

### 7. Ablation Study and Model Interpretability

- Compared models using different combinations of complaint, product, issue, company, and volume features.
- Investigated whether complaint volume improves predictive performance.
- Applied permutation importance to identify influential features.
- Examined Logistic Regression coefficients to understand the strongest positive and negative associations.

---

## Machine Learning Results

Performance on the held-out test dataset:

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.3896 | 0.9834 |
| Random Forest | 0.2977 | 0.9870 |
| Histogram Gradient Boosting | 0.3890 | 0.9885 |
| Volume-only Baseline | 0.0020 | 0.1132 |
| Historical Group-rate Baseline | 0.0999 | 0.8976 |

### Best Model

**Logistic Regression**

Logistic Regression achieved the best validation PR-AUC and the highest test PR-AUC among the three machine learning models.

Test performance:

- PR-AUC: **0.3896**
- ROC-AUC: **0.9834**
- Precision@5%: **6.63%**
- Recall@5%: **91.96%**
- Lift@5%: **18.39**
- Brier Score: **0.0027**

Histogram Gradient Boosting also achieved competitive performance, with a test PR-AUC of 0.3890 and ROC-AUC of 0.9885.

---

## Key Findings

- The dataset contains more than 18.7 million consumer complaint records.
- Credit reporting or other personal consumer reports was the largest product category, with incorrect information on reports representing the largest product–issue combination.
- The overall untimely response rate was approximately **0.602%**.
- Complaint volume alone was not an effective predictor of untimely responses.
- Spearman's correlation between product–issue group volume and untimely response rate was **-0.273** for groups with at least 1,000 known responses.
- Company-related features contributed substantially to predictive performance.
- Adding complaint volume features to the full Gradient Boosting model did not improve PR-AUC. Instead, PR-AUC decreased by 0.0239.
- The ablation study showed that company information was more predictive than product–issue volume alone.

---

## Project Limitations and Future Work

- Consumer complaint narratives were not included in the current analysis.
- Natural Language Processing (NLP) and text-based complaint classification can be explored in future work.
- Additional models and advanced feature engineering could be investigated.
- Further analysis could examine changes in company response patterns over time.
- The findings describe statistical associations and predictive patterns; they do not establish causal relationships or representativeness of all consumer experiences.

---

## Conclusion

This project provides a large-scale analysis of consumer financial complaints using statistical methods and machine learning. By combining exploratory data analysis, response timeliness investigation, predictive modeling, and model interpretability, the study identifies important patterns associated with untimely company responses.

The results demonstrate that company-related information provides substantial predictive value, while complaint volume alone does not reliably predict response timeliness. The project highlights the importance of appropriate evaluation metrics, temporal validation, and feature contribution analysis when developing machine learning models for highly imbalanced real-world datasets.

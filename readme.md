# Walmart Weekly Sales Forecasting

Machine Learning project focused on predicting Walmart weekly store sales using economic indicators, store characteristics, holiday effects, and temporal features.

The project follows a complete supervised learning workflow including data validation, preprocessing, feature engineering, model training, hyperparameter optimization, performance evaluation, and model interpretation.

---

# Academic & Business Context

This project was developed as part of the CDSD RNCP Level 6 certification pathway, specifically within **Bloc 3 – Predictive Analysis of Structured Data using Artificial Intelligence**.

The objective is to build a predictive model capable of estimating weekly sales with high accuracy while identifying the factors that most influence store performance.

Beyond forecasting, the project addresses several business questions:

* **Sales Forecasting:** Can weekly sales be accurately predicted using historical store and economic data?
* **Store Performance Drivers:** Which factors explain differences in sales across stores?
* **Economic Impact Analysis:** How do CPI, fuel prices, and unemployment influence sales performance?
* **Seasonality & Events:** Do holidays and temporal patterns contribute to sales fluctuations?

The project follows the Walmart case study provided by Jedha, where the marketing department seeks to better understand sales behavior and improve decision-making through predictive analytics.

---

# Technology Stack

### Data Processing

* Python
* Pandas
* NumPy

### Machine Learning

* Scikit-Learn
* Linear Regression
* Ridge Regression
* GridSearchCV

### Visualization

* Matplotlib
* Seaborn
* Plotly

### Environment

* Jupyter Notebook
* Visual Studio Code

---

# Dataset

The dataset contains weekly sales achieved by Walmart stores alongside several explanatory variables:

| Feature      | Description                                   |
| ------------ | --------------------------------------------- |
| Store        | Store identifier                              |
| Date         | Week observation date                         |
| Weekly_Sales | Weekly sales amount (target variable)         |
| Holiday_Flag | Indicates whether the week contains a holiday |
| Temperature  | Average local temperature                     |
| Fuel_Price   | Fuel price index                              |
| CPI          | Consumer Price Index                          |
| Unemployment | Unemployment rate                             |

The dataset originates from a modified Walmart forecasting dataset provided within the Jedha curriculum.

---

# Project Objectives

The project follows the supervised learning workflow defined in Bloc 3:

* Prepare structured data for machine learning.
* Build predictive models capable of estimating weekly sales.
* Evaluate predictive performance using regression metrics.
* Interpret model coefficients to understand the influence of business variables.
* Compare baseline and regularized models to improve generalization performance.

---

# Data Pipeline Overview

Although the dataset is relatively small and does not require distributed processing technologies such as Spark or cloud infrastructure, a Medallion Architecture was adopted to structure the data preparation workflow.

```text
Walmart_Store_sales.csv
            │
            ▼
 ┌─────────────────────┐
 │      Bronze         │
 │ Data Validation     │
 └──────────┬──────────┘
            │
            ▼
 ┌─────────────────────┐
 │      Silver         │
 │ Data Cleaning       │
 └──────────┬──────────┘
            │
            ▼
 ┌─────────────────────┐
 │       Gold          │
 │ Feature Engineering │
 └──────────┬──────────┘
            │
            ▼
 ┌─────────────────────┐
 │ Machine Learning    │
 └─────────────────────┘
```

---

# Repository Structure

```text
.
├── data
│   ├── outputs
│   └── raw
│
├── notebooks
│   ├── Walmart_Data_Engineering.ipynb
│   └── Walmart_Modeling.ipynb
│
├── requirements.txt
└── README.md
```

---

# Data Preparation Pipeline

## Bronze Layer – Data Validation & Quality Assessment

The Bronze layer focuses on understanding the raw dataset and identifying potential quality issues before applying transformations.

Validation checks include:

* Dataset overview
* Schema inspection
* Missing value analysis
* Duplicate detection
* Cardinality assessment
* Date validation
* Descriptive statistics
* Outlier identification

This stage provides a complete understanding of the dataset and establishes the foundation for subsequent cleaning operations.

---

## Silver Layer – Data Cleaning & Standardization

The Silver layer transforms the raw data into a clean and consistent analytical dataset.

### Missing Value Management

* Removal of observations with missing target values (`Weekly_Sales`)
* Removal of records with missing dates
* Median imputation for selected numerical variables

### Data Type Standardization

* Date conversion
* Numeric type validation
* Schema enforcement

### Outlier Treatment

Outliers are identified using the three-standard-deviation rule:

```text
[ mean - 3σ ; mean + 3σ ]
```

Applied to:

* Temperature
* Fuel Price
* CPI
* Unemployment

Records outside acceptable ranges are removed to improve model stability and reduce noise.

---

## Gold Layer – Feature Engineering & Exploratory Analysis

The Gold layer produces the final dataset used for machine learning.

### Temporal Feature Engineering

The original date column is transformed into machine-learning-friendly numerical features:

* Year
* Month
* Day
* Day of Week

### Exploratory Data Analysis

Several analyses are conducted to better understand sales patterns and feature relationships:

* Weekly sales distribution
* Store-level performance analysis
* Economic indicator distributions
* Correlation analysis
* Holiday impact analysis
* Temporal sales trends

The resulting Gold dataset becomes the final input for model training and evaluation.

---

# Machine Learning Pipeline

## Data Preprocessing

The explanatory variables are separated into categorical and numerical features.

### Categorical Features

* Store
* Holiday_Flag

### Numerical Features

* Temperature
* Fuel_Price
* CPI
* Unemployment
* Year
* Month
* Day
* DayOfWeek

A Scikit-Learn preprocessing pipeline is used to prepare the data before model training.

---

## Baseline Model – Linear Regression

A multiple Linear Regression model is trained as the baseline predictive model.

The objective is to estimate weekly sales while maintaining interpretability and providing insights into feature importance.

---

## Regularized Model – Ridge Regression

To evaluate potential overfitting and improve generalization, Ridge Regression models are trained using different regularization strengths.

Hyperparameter optimization is performed using GridSearchCV to identify the optimal regularization parameter.

---

# Model Comparison

| Model                | Train R² | Test R² | Train RMSE | Test RMSE |
| -------------------- | -------- | ------- | ---------- | --------- |
| Linear Regression    | 0.975    | 0.932   | 108,616    | 151,719   |
| Ridge (α = 1)        | 0.939    | 0.832   | 171,590    | 239,024   |
| Best Ridge (α = 0.1) | 0.974    | 0.921   | 111,349    | 163,996   |

---

# Model Evaluation

## Linear Regression

The baseline Linear Regression model achieved the strongest overall performance.

### Results

* Test R²: **0.932**
* Test RMSE: **151,719**

The relatively small difference between training and testing metrics indicates strong predictive capability while maintaining good generalization.

---

## Ridge Regression (α = 1)

Applying stronger regularization significantly reduced predictive performance.

The model became overly constrained and failed to capture the relationships present in the data.

---

## Optimized Ridge Regression

GridSearchCV identified **α = 0.1** as the optimal regularization strength.

The tuned Ridge model substantially improved upon the default Ridge model and achieved performance close to the baseline model.

However, it still remained slightly below Linear Regression on both R² and RMSE metrics.

---

# Feature Importance Analysis

Model coefficient analysis provides insight into the variables driving weekly sales predictions.

## Main Drivers of Sales

* Store-related variables are the dominant predictors of weekly sales.
* CPI is the most influential economic indicator.
* Holiday effects contribute to predictions but have a smaller impact.
* Temporal variables provide additional explanatory power.

The overall importance structure remains consistent across both Linear Regression and Ridge Regression models.

---

# Key Findings

## Sales Performance Varies Significantly Across Stores

Store-specific characteristics explain a large proportion of sales variability and remain the strongest predictors across all models.

## Economic Indicators Show Limited Individual Predictive Power

Among economic variables, CPI demonstrates the strongest influence on sales predictions, while fuel prices and unemployment contribute less significantly.

## Combining Multiple Information Sources Improves Forecast Accuracy

The best predictive performance is achieved when combining:

* Store information
* Economic indicators
* Holiday effects
* Temporal features

within a single modeling framework.

## Limited Evidence of Severe Overfitting

The difference between training and testing performance remains relatively small, indicating that the selected model generalizes well to unseen data.

---

# Final Model Selection

Although Ridge Regression successfully reduces coefficient magnitudes and improves model robustness, the baseline Linear Regression model remains the preferred solution.

### Reasons for Selection

* Highest Test R² (**0.932**)
* Lowest Test RMSE (**151,719**)
* Strong generalization performance
* Easier interpretability
* No evidence of significant overfitting

For this dataset, additional regularization introduces a small loss in predictive accuracy without providing sufficient gains in model generalization.

---

# Future Improvements

* Evaluate additional supervised learning algorithms such as Random Forest Regressors and Gradient Boosting.
* Explore advanced feature engineering techniques.
* Compare feature selection approaches.
* Investigate dimensionality reduction methods such as PCA.
* Extend the analysis with unsupervised learning techniques for store segmentation.
* Compare machine learning models with dedicated time-series forecasting approaches.


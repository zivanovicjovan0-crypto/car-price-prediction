# Car Price Prediction using Machine Learning

## Project Overview

This project predicts the price of used cars in USD using machine learning regression models.

The goal is to estimate the market value of a vehicle based on its characteristics such as:

- Make
- Model
- Year
- Mileage
- Fuel Type
- Engine Volume
- Transmission
- Drive Unit
- Vehicle Segment
- Color
- Condition

---

## Dataset

Dataset used:

- cars.csv

Target variable:

- priceUSD

---

## Project Structure

```
car-price-prediction/

│
├── data/
│   └── cars.csv
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── model_comparison.py
│
├── models/
│   └── car_price_model.joblib
│
├── README.md
└── requirements.txt
```

---

## Exploratory Data Analysis (EDA)

EDA included:

- Dataset overview
- Missing values analysis
- Numerical statistics
- Categorical statistics
- Price distribution
- Outlier detection
- Correlation analysis
- Brand distribution
- Fuel type distribution
- Transmission analysis
- Drive unit analysis

---

## Data Cleaning

Performed operations:

- Removed duplicate rows
- Standardized column names
- Removed invalid prices
- Removed invalid years
- Removed invalid mileage values

---

## Feature Engineering

New features created:

- car_age
- mileage_per_year
- engine_volume_liters
- is_newer_car
- is_high_mileage
- brand_model

---

## Data Preprocessing

The preprocessing pipeline includes:

- SimpleImputer
- StandardScaler
- OneHotEncoder
- Train/Test Split (80/20)

---

## Machine Learning Models

The following regression algorithms were tested:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

---

## Model Comparison

| Model | MAE | R² |
|------|------:|------:|
| Random Forest | 1076.00 | 0.8771 |
| Gradient Boosting | 1588.15 | 0.8453 |
| Decision Tree | 1357.54 | 0.8441 |
| Linear Regression | 2055.68 | 0.7464 |

---

## Final Model

The final selected model is:

**Random Forest Regressor**

Performance:

- MAE: 1076 USD
- RMSE: 3016.72 USD
- R²: 0.8771

The Random Forest achieved the best overall predictive performance and was selected as the final model.

---

## How to Run

1. Clone the repository

```
git clone <repository_url>
```

2. Install dependencies

```
pip install -r requirements.txt
```

3. Run the notebooks or Python scripts in the following order:

- data_cleaning.py
- feature_engineering.py
- data_preprocessing.py
- model_training.py
- model_evaluation.py
- model_comparison.py

---

## Author

Jovan Zivanovic
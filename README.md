
# Predicting Global Video Game Sales Using Machine Learning

## Project Overview

This project investigates the effectiveness of machine learning models in predicting global video game sales using historical game characteristics and review data.

Four regression algorithms were developed and evaluated to identify a suitable predictive approach and examine the factors associated with commercial performance.

## Dataset

The dataset was obtained from Kaggle and originally contained 16,719 observations and 16 variables, covering video game releases from 1980 to 2020.

Predictor variables include:

- Platform
- Release year
- Genre
- Publisher
- Developer
- Critic scores and review counts
- User scores and review counts
- ESRB rating

The target variable is global sales, measured in millions of units.

### Global Sales Distribution
<img width="868" height="547" alt="image" src="https://github.com/user-attachments/assets/4eba495e-a0a4-4f55-8e5b-ba2df1617fb6" />
Global video game sales exhibit a strongly right-skewed distribution, with 87.58% of games selling fewer than one million units.

https://www.kaggle.com/datasets/ibriiee/video-games-sales-dataset-2022-updated-extra-feat

## Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Methodology

1. Exploratory data analysis
2. Data cleaning and missing value imputation
3. Feature engineering and categorical encoding
4. 80/20 training and testing split
5. Regression model development
6. Five-fold cross-validation and hyperparameter tuning
7. Model performance evaluation
8. Feature importance and residual analysis

Regional sales variables were excluded to prevent direct target leakage. Data preprocessing produced 97 numerical features.

## Machine Learning Models

- Linear Regression
- Decision Tree Regression
- Random Forest Regression
- Gradient Boosting Regression

Models were evaluated using mean absolute error (MAE), root mean squared error (RMSE), and the coefficient of determination (R²).

## Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline | 0.6145 | 2.0536 | -0.0004 |
| Linear Regression | 0.5112 | 1.8336 | 0.2025 |
| Decision Tree | 0.4772 | 1.6230 | 0.3752 |
| Tuned Decision Tree | 0.5030 | 1.9209 | 0.1248 |
| Random Forest | 0.4042 | 1.6950 | 0.3185 |
| Tuned Random Forest | 0.3999 | 1.7469 | 0.2761 |
| Gradient Boosting | 0.4291 | 1.7156 | 0.3018 |
| Tuned Gradient Boosting | 0.4192 | 1.6743 | 0.3351 |

Tuned Gradient Boosting was selected as the preferred model based on cross-validation performance, although other models outperformed it on individual testing metrics.

Compared with the mean-prediction baseline, it achieved:

- 31.8% reduction in MAE
- 18.5% reduction in RMSE

  ### Actual vs. Predicted Sales
 <img width="889" height="690" alt="image" src="https://github.com/user-attachments/assets/c452d33f-cc3e-419e-84b2-c2b294357a2b" />
 The tuned Gradient Boosting model captures general sales patterns but struggles to accurately predict extreme sales values.


## Key Findings

- Global video game sales exhibited a strongly right-skewed distribution.
- Nonlinear models generally outperformed linear regression.
- User review count, platform, critic score, and publisher were influential predictors in the selected model.
- Extreme sales values remained difficult to predict.

### Feature Importance
<img width="989" height="590" alt="image" src="https://github.com/user-attachments/assets/4394720f-4b1c-4520-8ba0-45e542321041" />
User review count, platform, critic score, and publisher were among the most influential predictors in the tuned Gradient Boosting model. Feature importance reflects model reliance rather than causation.


## Limitations and Future Work

- Investigate logarithmic transformations of the target variable.
- Incorporate additional predictors, such as marketing budgets and franchise popularity.
- Explore methods for reducing overfitting.
- Integrate preprocessing into cross-validation pipelines and reserve an independent holdout dataset.
- Distinguish retrospective sales estimation from pre-release forecasting.

## Skills Demonstrated

- Exploratory data analysis
- Statistical analysis
- Data preprocessing
- Feature engineering
- Predictive modeling
- Machine learning
- Data visualization
- Model evaluation
- Technical report writing

## Author

Jenna Crutchfield  
Western Carolina University  
Applied Mathematics

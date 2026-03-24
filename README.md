# Titanic Survival Prediction

## Project Overview
This project builds a Logistic Regression model to predict whether a passenger survived the Titanic disaster based on features like age, gender, ticket class, and more.

## Dataset Description
The **Titanic Dataset** contains 891 passenger records with the following key features:

| Feature | Description |
|---------|-------------|
| Pclass | Ticket class (1st, 2nd, 3rd) |
| Sex | Gender (male/female) |
| Age | Age in years |
| SibSp | # of siblings/spouses aboard |
| Parch | # of parents/children aboard |
| Fare | Passenger fare |
| Embarked | Port of embarkation (C, Q, S) |
| Survived | **Target** — 0 = No, 1 = Yes |

## Technologies Used
- **Python 3**
- **pandas** — Data manipulation
- **NumPy** — Numerical operations
- **seaborn & matplotlib** — Visualization
- **scikit-learn** — Model training & evaluation

## Workflow

1. **Load Dataset** — Read `Titanic-Dataset.csv` into a DataFrame.
2. **Data Preprocessing**:
   - Fill missing `Age` values with the mean.
   - Fill missing `Embarked` values with the mode.
   - Drop the `Cabin` column (too many missing values).
   - Encode `Sex` as numeric (male=0, female=1).
   - One-hot encode `Embarked`.
   - Drop non-predictive columns (`Name`, `Ticket`, `PassengerId`).
3. **Train-Test Split** — 80:20 ratio with `random_state=42`.
4. **Model Training** — Logistic Regression (`max_iter=1000`).
5. **Evaluation** — Accuracy score and classification report.
6. **Visualizations**:
   - Survival count bar chart
   - Survival rate by gender bar chart

## Results
- **Model**: Logistic Regression
- **Train/Test Split**: 80/20
- The model effectively identifies survival patterns based on passenger demographics and ticket information.

## How to Run

```bash
# Ensure you have the Titanic-Dataset.csv in the same directory
python titanic_survival_prediction.py
```

Required libraries are auto-installed by the script. Alternatively, install manually:

```bash
pip install pandas numpy seaborn matplotlib scikit-learn
```

## Visualizations
- **Survival Count**: Shows the distribution of survived vs. not survived passengers.
- **Survival Rate by Gender**: Highlights the significant difference in survival rates between male and female passengers.


## Author
**Mayur Patil**  
[![GitHub](https://img.shields.io/badge/GitHub-Mayur2004566-black?logo=github)](https://github.com/Mayur2004566)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Mayur%20Patil-blue?logo=linkedin)](https://linkedin.com/in/mayur-patil45)

---

> If you found this project helpful, please give it a star on GitHub!
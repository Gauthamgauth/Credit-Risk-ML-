# Credit Risk Prediction

Credit Risk Prediction is a machine learning application that estimates how likely a loan is to default, using only what is known when the loan is issued. It is trained on LendingClub loans with XGBoost and comes with a Streamlit web app.

## 1. Overview

---

The project covers the full path from raw data to a working app:

- Cleans 2.26 million loan records and keeps the 1.3 million that are finished.
- Trains a model that gives each loan a default probability.
- Flags each loan as higher or lower risk using a cut-off.
- Lets users enter loan and applicant details in a web app and get a prediction.

## 2. Motivation

---

Lenders lose money when loans are not repaid, but rejecting too many applicants also costs them good customers. Ranking loans by risk helps a lender decide which ones need a closer look.

The project also aims to measure performance honestly. Loan data contains columns that are only filled in after a loan goes bad, and using them makes a model look better than it really is. They are removed here, and the model is tested on newer loans than it was trained on.

## 3. Results

---

Tested on 173,949 loans issued from April to December 2016:

| Model | ROC AUC | Average precision |
|---|---|---|
| Interest rate only | 0.671 | 0.392 |
| Logistic regression | 0.698 | 0.430 |
| **XGBoost** | **0.713** | **0.451** |

At the chosen cut-off, XGBoost has:

| Precision (default) | Recall (default) | F1 score (default) | Accuracy |
|---|---|---|---|
| 0.41 | 0.60 | 0.48 | 0.68 |

Always guessing "paid" would be 75% accurate but would catch no defaults, so accuracy alone is misleading here.

Actual defaults rise steadily from 5% in the safest tenth of loans to 54% in the riskiest:

![Predicted and actual default rate by risk group](outputs/predicted_vs_actual.png)

![Most important features](outputs/feature_importance.png)

## 4. Requirements & Constraints

---

### 4.1 Functional Requirements

- Users can enter loan and applicant details and get a default probability.
- Users can see whether the loan is above or below the risk cut-off.
- Developers can predict one loan or many from Python.
- The model can be retrained with one command.

### 4.2 Non-functional Requirements

- Training and prediction prepare loans with the same code.
- Training gives the same result each time in the same environment.
- Training runs on a laptop with 8 GB of RAM.

### 4.3 Constraints

- The data file is 1.2 GB, too large for GitHub, so it must be downloaded separately.
- Only information available when the loan is issued can be used.

### 4.4 Out-of-scope

- Real lending decisions. This is a learning project.
- Applicants who were rejected, because the data only contains approved loans.

## 5. Methodology

---

### 5.1 Problem Statement

Binary classification: predict whether a loan will be fully paid (0) or default (1).

### 5.2 Data

The LendingClub data has 2,260,668 loans issued from 2007 to 2018, with 145 columns. Loans still being repaid are left out because their outcome is unknown.

The model uses 59 features, including loan amount, term, interest rate, grade, income, debt-to-income ratio and credit history.

![Data overview](outputs/data_overview.png)

### 5.3 Techniques

- **Leakage removal:** payments, recoveries, hardship and settlement columns are dropped.
- **Time-based split:**

| Set | Loans issued | Loans | Default rate |
|---|---|---|---|
| Train | Up to December 2015 | 825,575 | 18.5% |
| Validation | January to March 2016 | 100,762 | 22.3% |
| Test | April to December 2016 | 173,949 | 25.4% |

- **Encoding:** ordered categories such as grade keep their order, and the others are one-hot encoded.
- **Model comparison:** XGBoost is compared with logistic regression and with the interest rate alone.
- **Early stopping and cut-off:** both are chosen on the validation loans, not the test loans.

## 6. Architecture

---

```mermaid
flowchart LR
    A[Data/loan.csv] --> B[train.py]
    B --> C[Saved model]
    B --> D[Scores and charts]
    C --> E[credit_risk.py]
    E --> F[app.py]
    E --> G[Python code or notebook]
```

| File | Purpose |
|---|---|
| `train.py` | Trains, tests and saves the model |
| `credit_risk.py` | Shared data preparation and prediction code |
| `app.py` | Streamlit web app |
| `Notebooks/1_EDA,risk pred.ipynb` | Data exploration and training, step by step |
| `Notebooks/pipelines.ipynb` | Examples of using the saved model |
| `models/` | Trained model |
| `outputs/` | Test scores and charts |

## 7. Pipeline

---

`Data`: The CSV is read in chunks, keeping only finished loans.

`Preprocessing`: Leaky, mostly empty and unhelpful columns are removed, and categories are encoded.

`Model Training`: Logistic regression and XGBoost are trained on the older loans.

`Model Evaluation`: Both are tested on newer loans, and the scores and charts are saved.

`Saved Model`: The preprocessing, model and cut-off are saved in one file, so predictions always match training.

`Web App`: Users enter loan details, and the app shows the default probability and risk level.

## 8. Technologies Used

---

- **Python 3.12**
- **pandas and NumPy:** data loading and cleaning
- **scikit-learn:** preprocessing, baseline model and evaluation
- **XGBoost:** final model
- **Matplotlib and seaborn:** charts
- **Streamlit:** web app

## 9. Installation

---

1. Clone the repository:
```
git clone https://github.com/Gauthamgauth/Credit-Risk-ML-.git
cd Credit-Risk-ML-
```

2. Set up a virtual environment:
```
conda create -n credit-risk python=3.12 -y
conda activate credit-risk
```

3. Install the required dependencies:
```
pip install -r requirements.txt
```

4. Run the application:
```
python -m streamlit run app.py
```

The trained model is included, so the app works without the data.

## 10. Usage

---

### Web app

1. Open http://localhost:8501 in your browser.
2. Enter the loan and applicant details. Fields the app does not ask for use typical values.
3. Click **Predict** to see the default probability and risk level.

Sample inputs to try, leaving everything else as it is:

| Input | Safer | Average | Riskier |
|---|---|---|---|
| Loan amount | $8,000 | $12,000 | $25,000 |
| Term | 36 months | 36 months | 60 months |
| Interest rate | 7% | 13.5% | 22% |
| Sub-grade | A4 | C1 | E3 |
| Annual income | $95,000 | $60,000 | $45,000 |
| Debt-to-income ratio | 10% | 18% | 30% |
| Home ownership | MORTGAGE | RENT | RENT |
| **Default probability** | **about 3%** | **about 15%** | **about 48%** |

### Python

```python
import pandas as pd
from credit_risk import load_model, predict_credit_risk

loans = pd.read_csv("Data/loan.csv", nrows=100)
print(predict_credit_risk(loans, load_model()))
```

### Retrain the model

Download the LendingClub loan data, save it as `Data/loan.csv`, and run:

```
python train.py
```

This takes about 4 minutes on a 12-thread laptop.

## 11. Limitations

---

- **Probabilities run low.** The model predicts 18.7% on average, but 25.4% of the test loans defaulted, because defaults rose in 2016. The ranking is more reliable than the exact percentage.
- **It relies on LendingClub's own grade and interest rate,** so it would need changes to work for another lender.

## 12. Contributing

---

Contributions are welcome:

1. Fork the repository.
2. Create a new branch (`git checkout -b feature-branch`).
3. Commit your changes (`git commit -m "Add new feature"`).
4. Push to the branch (`git push origin feature-branch`).
5. Create a new Pull Request.

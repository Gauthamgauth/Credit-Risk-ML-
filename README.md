# Credit Risk Prediction

Predicts how likely a loan is to default, using only what is known when the loan is issued. Trained on LendingClub loans with XGBoost, with a Streamlit app for trying it out.

## Results

Trained on 825,575 loans issued up to December 2015 and tested on 173,949 loans issued from April to December 2016.

| Model | ROC AUC | Average precision |
|---|---|---|
| Interest rate only | 0.671 | 0.392 |
| Logistic regression | 0.698 | 0.430 |
| **XGBoost** | **0.713** | **0.451** |

At the chosen cut-off, the model catches 60% of defaults, and 41% of the loans it flags do default. Overall, 25% of the test loans defaulted.

![Predicted and actual default rate by risk group](outputs/predicted_vs_actual.png)

![Most important features](outputs/feature_importance.png)

## Setup

Tested with Python 3.12.

```bash
git clone https://github.com/Gauthamgauth/Credit-Risk-ML-.git
cd Credit-Risk-ML-
pip install -r requirements.txt
```

## Run the app

The trained model is included, so the app works without the data.

```bash
python -m streamlit run app.py
```

## Train the model

The data is too large for GitHub. Download the LendingClub loan data (2007 to 2018, 145 columns) and save it as `Data/loan.csv`. Then run:

```bash
python train.py
```

This takes about 4 minutes on a 12-thread laptop with 8 GB of RAM. It saves the model to `models/` and the scores and charts to `outputs/`.

## Predict from Python

```python
import pandas as pd
from credit_risk import load_model, predict_credit_risk

loans = pd.read_csv("Data/loan.csv", nrows=100)
print(predict_credit_risk(loans, load_model()))
```

Each loan gets a `default_probability` and a `high_risk` flag.

## How it works

1. **Target:** charged-off and defaulted loans count as 1, and fully paid loans as 0. Loans still being repaid are left out because their outcome is unknown.
2. **No leakage:** columns filled in after the loan is issued, such as payments, recoveries and settlement flags, are removed.
3. **Split by time:** the model trains on older loans and is tested on newer ones. Loans from January to March 2016 are used for early stopping and for choosing the cut-off.
4. **One saved pipeline:** the preprocessing is saved with the model, so predictions use the same encoding as training.

## Project files

| File | Purpose |
|---|---|
| `train.py` | Trains, tests and saves the model |
| `credit_risk.py` | Shared data preparation and prediction code |
| `app.py` | Streamlit app |
| `Notebooks/1_EDA,risk pred.ipynb` | Data exploration and training, step by step |
| `Notebooks/pipelines.ipynb` | Examples of using the saved model |
| `models/` | Trained model |
| `outputs/` | Test scores and charts |

## Limitations

- **Probabilities run low.** The model predicts 18.7% on average, but 25.4% of the test loans defaulted, because defaults rose in 2016. The ranking is more reliable than the exact percentage.
- **It only learned from approved loans,** so it may not work well for applicants LendingClub would have rejected.
- **It uses LendingClub's own grade and interest rate,** so it would need changes to work for another lender.
- This is a learning project and should not be used for real lending decisions.

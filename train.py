"""Train the credit risk model and save it with its charts and scores.

Run from the project folder:  python train.py
Model:   models/credit_risk_pipeline.joblib
Results: outputs/
"""
import time
import zipfile

import joblib
import matplotlib

matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, classification_report,
                             confusion_matrix, precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from credit_risk import (CATEGORICAL, DATA_CSV, DATA_ZIP, MODEL_PATH, ORDERED, ROOT, UNORDERED,
                         load_model, predict_credit_risk, prepare)

OUTPUTS = ROOT / "outputs"
SEED = 42
BLUE, ORANGE = "#257de0", "#f47230"

PAID = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
DEFAULTED = ["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"]

# Known only after the loan is issued, so using them would leak the answer.
LEAKY = ["recoveries", "collection_recovery_fee", "total_rec_late_fee", "total_rec_int", "total_pymnt",
         "total_pymnt_inv", "total_rec_prncp", "out_prncp", "out_prncp_inv", "last_pymnt_amnt",
         "last_pymnt_d", "last_credit_pull_d", "next_pymnt_d", "pymnt_plan", "hardship_flag",
         "debt_settlement_flag"]
# Empty, constant, free text, or almost identical to another column.
NOT_USEFUL = ["id", "member_id", "url", "desc", "policy_code", "emp_title", "title", "zip_code",
              "earliest_cr_line", "funded_amnt", "funded_amnt_inv", "installment", "num_sats", "num_bc_sats"]


def open_data():
    if DATA_CSV.exists():
        return open(DATA_CSV, "rb")
    return zipfile.ZipFile(DATA_ZIP).open("loan.csv")


def load_data():
    """Read the file in chunks, keep finished loans and add the target (1 = default)."""
    missing, total_rows, parts = 0, 0, []
    with open_data() as f:
        for chunk in pd.read_csv(f, encoding="latin-1", chunksize=100_000, low_memory=False):
            total_rows += len(chunk)
            missing = missing + chunk.isna().sum()
            chunk = chunk[chunk["loan_status"].isin(PAID + DEFAULTED)].drop(columns=LEAKY + NOT_USEFUL)
            numeric = chunk.select_dtypes("number").columns
            parts.append(chunk.astype({col: "float32" for col in numeric}))

    mostly_empty = missing[missing / total_rows > 0.5].index
    df = pd.concat([p.drop(columns=mostly_empty, errors="ignore") for p in parts], ignore_index=True)
    df["target"] = df["loan_status"].isin(DEFAULTED).astype("int8")
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df = df.drop(columns="loan_status")
    for col in CATEGORICAL:
        df[col] = df[col].str.strip().astype("category")
    print(f"Read {total_rows:,} loans, kept {len(df):,} finished ones, default rate {df['target'].mean():.1%}")
    return df


def split_by_time(df):
    """Train on loans up to 2015, validate on January-March 2016, test on April-December 2016."""
    date = df["issue_d"]
    masks = {
        "train": date <= "2015-12-01",
        "validation": (date >= "2016-01-01") & (date <= "2016-03-01"),
        "test": (date >= "2016-04-01") & (date <= "2016-12-01"),
    }
    # Drop columns that are nearly empty or constant in the training period.
    train = df[masks["train"]]
    features = [c for c in df.columns if c not in ("target", "issue_d")
                and train[c].isna().mean() <= 0.5 and train[c].nunique() > 1]
    del train
    splits = {}
    for name, mask in masks.items():
        splits[name] = (prepare(df[mask], features), df.loc[mask, "target"].to_numpy())
        print(f"{name:<11}{mask.sum():>9,} loans, {len(features)} features, "
              f"default rate {splits[name][1].mean():.1%}")
    return splits, features


def make_preprocessor(features):
    ordered = [c for c in ORDERED if c in features]
    unordered = [c for c in UNORDERED if c in features]
    numeric = [c for c in features if c not in CATEGORICAL]
    return ColumnTransformer([
        ("ordered", OrdinalEncoder(categories=[ORDERED[c] for c in ordered], dtype="float32",
                                   handle_unknown="use_encoded_value", unknown_value=np.nan), ordered),
        ("unordered", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                                    sparse_output=False, dtype="float32"), unordered),
        ("numeric", "passthrough", numeric),
    ], verbose_feature_names_out=False)


def train_logistic(X, y, features):
    """Baseline, trained on up to 200,000 loans to keep it quick."""
    sample = np.random.default_rng(SEED).permutation(len(X))[:200_000]
    model = make_pipeline(make_preprocessor(features), SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=1000))
    return model.fit(X.iloc[sample], y[sample])


def train_xgboost(X, y, X_val, y_val, features):
    preprocessor = make_preprocessor(features).fit(X)
    model = xgboost.XGBClassifier(
        n_estimators=2000, learning_rate=0.05, max_depth=6, min_child_weight=50, subsample=0.8,
        colsample_bytree=0.8, eval_metric="auc", early_stopping_rounds=30, random_state=SEED, n_jobs=-1,
    )
    model.fit(preprocessor.transform(X), y, eval_set=[(preprocessor.transform(X_val), y_val)], verbose=100)
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def best_threshold(y, probability):
    """Cut-off with the best F1 score."""
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-9)
    return float(thresholds[f1.argmax()])


def evaluate(y, probability, threshold, baselines):
    """Print the test scores and save them to outputs/results.txt."""
    predicted = (probability >= threshold).astype(int)
    scores = pd.DataFrame({name: {"ROC AUC": roc_auc_score(y, s), "Average precision": average_precision_score(y, s)}
                           for name, s in (baselines | {"XGBoost": probability}).items()}).T.round(4)
    matrix = pd.DataFrame(confusion_matrix(y, predicted), index=["actually paid", "actually default"],
                          columns=["predicted paid", "predicted default"])
    report = "\n\n".join([
        f"Test loans: {len(y):,}",
        scores.to_string(),
        f"Cut-off: {threshold:.3f}",
        classification_report(y, predicted, target_names=["paid", "default"]),
        matrix.to_string(),
        f"Average predicted {probability.mean():.1%}, actual {y.mean():.1%}, "
        f"Brier score {brier_score_loss(y, probability):.4f}",
    ])
    print("\n" + report)
    (OUTPUTS / "results.txt").write_text(report + "\n", encoding="utf-8")


def save_chart(name):
    plt.tight_layout()
    plt.savefig(OUTPUTS / name, dpi=130)
    plt.close()


def plot_data(df):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    counts = df["target"].value_counts().sort_index()
    bars = axes[0, 0].bar(["Paid", "Default"], counts, color=BLUE, width=0.5)
    axes[0, 0].bar_label(bars, [f"{n:,}\n({n / len(df):.0%})" for n in counts], padding=3)
    axes[0, 0].set(title="Finished loans by outcome", ylabel="Loans", ylim=(0, counts.max() * 1.18))
    axes[0, 0].yaxis.set_major_formatter("{x:,.0f}")

    rates = df.groupby("grade", observed=True)["target"].mean() * 100
    bars = axes[0, 1].bar(rates.index.astype(str), rates, color=BLUE, width=0.6)
    axes[0, 1].bar_label(bars, fmt="%.0f%%", padding=3)
    axes[0, 1].set(title="Default rate by loan grade", xlabel="Grade", ylabel="Default rate (%)")

    axes[1, 0].hist(df["loan_amnt"], bins=40, color=BLUE, edgecolor="white")
    axes[1, 0].set(title="Loan amount", xlabel="Loan amount ($)", ylabel="Loans")
    axes[1, 0].xaxis.set_major_formatter("{x:,.0f}")
    axes[1, 0].yaxis.set_major_formatter("{x:,.0f}")

    by_year = df.groupby(df["issue_d"].dt.year)["target"].mean() * 100
    axes[1, 1].plot(by_year.index, by_year, color=BLUE, marker="o", linewidth=2)
    axes[1, 1].set(title="Default rate by issue year", xlabel="Issue year", ylabel="Default rate (%)")
    axes[1, 1].set_ylim(0)
    save_chart("data_overview.png")


def plot_calibration(y, probability):
    groups = pd.DataFrame({"group": pd.qcut(probability, 10, labels=False) + 1,
                           "predicted": probability * 100, "actual": y * 100}).groupby("group").mean()
    ax = groups["predicted"].plot(figsize=(8, 4), color=BLUE, marker="o", linewidth=2, label="Predicted")
    groups["actual"].plot(ax=ax, color=ORANGE, marker="s", linewidth=2, label="Actual")
    ax.set(title="Predicted and actual default rate by risk group", ylabel="Default rate (%)",
           xlabel="Risk group (1 = safest, 10 = riskiest)", xticks=range(1, 11))
    ax.set_ylim(0)
    ax.legend(frameon=False)
    save_chart("predicted_vs_actual.png")


def plot_importance(pipeline, X):
    """Average size of each feature's effect on the prediction (SHAP values)."""
    preprocessor, model = pipeline["preprocess"], pipeline["model"]
    part = preprocessor.transform(X.sample(min(20_000, len(X)), random_state=SEED))
    effects = model.get_booster().predict(xgboost.DMatrix(part), pred_contribs=True,
                                          iteration_range=(0, model.best_iteration + 1))[:, :-1]
    top = pd.Series(np.abs(effects).mean(axis=0), index=preprocessor.get_feature_names_out()).nlargest(15)[::-1]
    ax = top.plot.barh(figsize=(8, 5), color=BLUE, width=0.6)
    ax.set(title="15 most important features", xlabel="Average effect on the prediction (log-odds)", ylabel="")
    save_chart("feature_importance.png")


def main():
    start = time.time()
    OUTPUTS.mkdir(exist_ok=True)
    sns.set_theme(style="white", rc={"axes.spines.top": False, "axes.spines.right": False,
                                     "axes.edgecolor": "#cccccc"})

    print("1. Loading data")
    df = load_data()
    plot_data(df)

    print("\n2. Splitting by time")
    splits, features = split_by_time(df)
    del df
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = splits.values()

    print("\n3. Training")
    logistic = train_logistic(X_train, y_train, features)
    pipeline = train_xgboost(X_train, y_train, X_val, y_val, features)
    threshold = best_threshold(y_val, pipeline.predict_proba(X_val)[:, 1])

    print("\n4. Testing")
    probability = pipeline.predict_proba(X_test)[:, 1]
    evaluate(y_test, probability, threshold, {
        "Interest rate only": X_test["int_rate"].to_numpy(),
        "Logistic regression": logistic.predict_proba(X_test)[:, 1],
    })
    plot_calibration(y_test, probability)
    plot_importance(pipeline, X_test)

    print("\n5. Saving")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "threshold": threshold,
        "features": features,
        "defaults": {c: X_train[c].mode()[0] if c in CATEGORICAL else float(X_train[c].median()) for c in features},
        "options": {c: sorted(X_train[c].dropna().unique()) for c in UNORDERED if c in features},
        "test_auc": float(roc_auc_score(y_test, probability)),
    }, MODEL_PATH)
    again = predict_credit_risk(X_test.head(1000), load_model())["default_probability"]
    if not np.allclose(again, probability[:1000]):
        raise RuntimeError("The saved model gives different predictions after reloading.")
    print(f"Model:   {MODEL_PATH}\nResults: {OUTPUTS}\nDone in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()

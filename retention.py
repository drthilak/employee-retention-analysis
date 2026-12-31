"""Compare the dissertation classifiers on synthetic data and audit reported counts."""

import argparse


# Rows are actual classes 0 and 1. Columns are predictions 0 and 1.
# Source: the two confusion matrices in the original dissertation.
MATRICES = {
    "Logistic regression": ((5, 6), (6, 17)),
    "Random forest": ((6, 5), (3, 20)),
}


def report_original():
    """Recompute the accuracy and class balance without individual answers."""
    print("Original study | aggregate results")
    for name, matrix in MATRICES.items():
        support = tuple(map(sum, matrix))
        assert support == (11, 23)
        n = sum(support)
        correct = sum(row[i] for i, row in enumerate(matrix))
        balanced = sum(row[i] / support[i] for i, row in enumerate(matrix)) / 2
        print(f"{name:20} {correct}/{n}   accuracy {correct/n:.1%}   "
              f"balanced accuracy {balanced:.1%}")
    print("Decision tree        17/34   accuracy 50.0%   (saved classification report)")
    print("Majority benchmark   23/34   accuracy 67.6%   (test composition)")


def synthetic_survey():
    """Generate fictional responses from a fixed seed, independent of study data."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(42)
    fields = ["work_env_satisfaction", "career_dev_satisfaction",
              "stress_level", "work_life_balance", "compensation_satisfaction"]
    x = pd.DataFrame(rng.integers(1, 6, (300, len(fields))), columns=fields)
    log_odds = (0.8 * (x.stress_level - 3)
                - 0.6 * (x.work_env_satisfaction - 3)
                - 0.5 * (x.career_dev_satisfaction - 3)
                - 0.3 * (x.work_life_balance - 3))
    x["left_company"] = np.where(rng.random(len(x)) < 1 / (1 + np.exp(-log_odds)), 2, 1)
    x.loc[rng.choice(len(x), 15, replace=False), "work_life_balance"] = np.nan
    return x


def compare(df):
    """Adapt the three original estimators, learning imputation only on training rows."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.tree import DecisionTreeClassifier

    y = df["left_company"].map({1: 0, 2: 1})
    if y.isna().any() or y.nunique() != 2:
        raise ValueError("Expected two outcome codes, 1 and 2, with no missing values.")
    X = df.drop(columns=["left_company"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    models = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Decision tree": DecisionTreeClassifier(random_state=42),
        "Random forest": RandomForestClassifier(random_state=42, n_estimators=100),
    }
    print("\nSynthetic demonstration | these scores use generated data")
    for name, estimator in models.items():
        model = make_pipeline(SimpleImputer(strategy="mean"), estimator)
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        print(f"{name:20} accuracy {accuracy_score(y_test, predicted):.1%}   "
              f"balanced accuracy {balanced_accuracy_score(y_test, predicted):.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="also train on fictional data")
    args = parser.parse_args()
    report_original()
    if args.demo:
        compare(synthetic_survey())

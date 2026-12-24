import joblib
import numpy as np
import pandas as pd

from importlib import import_module

from sklearn.calibration import CalibratedClassifierCV

from sklearn.dummy import DummyClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score
)

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)

from sklearn.neighbors import KNeighborsClassifier

from sklearn.svm import LinearSVC

from sklearn.tree import DecisionTreeClassifier

from threadpoolctl import threadpool_limits

from churn import (
    MODEL,
    REPORTS,
    build_model,
    load_split
)


# Different models and hyperparameters

def candidates(use_xgboost):

    yield "Baseline", DummyClassifier(
        strategy="prior"
    )

    # Logistic Regression

    for c in [0.1, 1, 10]:

        yield f"Logistic C={c}", LogisticRegression(
            C=c,
            max_iter=1500
        )

    # Decision Tree

    for d in [4, 7]:

        yield f"Tree depth={d}", DecisionTreeClassifier(
            max_depth=d,
            min_samples_leaf=20,
            random_state=42
        )

    # KNN

    for k in [15, 45]:

        yield f"KNN k={k}", KNeighborsClassifier(
            n_neighbors=k
        )

    # Random Forest

    for d in [6, 12]:

        yield f"Forest depth={d}", RandomForestClassifier(
            n_estimators=100,
            max_depth=d,
            min_samples_leaf=5,
            random_state=42
        )

    # Support Vector Machine

    yield "Linear SVM", CalibratedClassifierCV(
        LinearSVC(
            C=0.1,
            max_iter=5000,
            random_state=42
        ),
        cv=3
    )

    # Gradient Boosting

    for n in [7, 15]:

        yield f"Boosting leaves={n}", (
            HistGradientBoostingClassifier(
                max_leaf_nodes=n,
                learning_rate=0.06,
                random_state=42
            )
        )

    # Optional XGBoost

    if use_xgboost:

        import xgboost

        for d in [3, 5]:

            yield f"XGBoost depth={d}", xgboost.XGBClassifier(
                max_depth=d,
                n_estimators=100,
                learning_rate=0.06,
                random_state=42,
                n_jobs=1
            )


# Training function

@threadpool_limits.wrap(limits=1)
def train(use_xgboost=False):

    X_train, X_test, y_train, y_test = load_split()

    # Five-fold cross-validation

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    folds = list(
        cv.split(X_train, y_train)
    )

    results = []

    best_ap = -1

    # Train and compare models

    for name, classifier in candidates(use_xgboost):

        print("Training", name, flush=True)

        model = build_model(classifier)

        # Out-of-fold predictions

        oof = cross_val_predict(
            model,
            X_train,
            y_train,
            cv=folds,
            method="predict_proba"
        )[:, 1]

        # Calculate average precision

        ap = np.mean([

            average_precision_score(
                y_train.iloc[idx],
                oof[idx]
            )

            for _, idx in folds

        ])

        results.append({
            "model": name,
            "mean_AP": ap
        })

        # Select best model

        if name != "Baseline" and ap > best_ap:

            best_ap = ap

            winner = name

            best_model = model

            best_oof = oof

    # Model comparison table

    comparison = pd.DataFrame(
        results
    ).sort_values(
        "mean_AP",
        ascending=False
    )

    # Threshold optimization

    threshold = max(

        [i / 100 for i in range(1, 100)],

        key=lambda t: f1_score(
            y_train,
            best_oof >= t
        )
    )

    # Train best model on complete training data

    best_model.fit(X_train, y_train)

    # Test predictions

    p = best_model.predict_proba(X_test)[:, 1]

    predicted = (p >= threshold).astype(int)

    # Model evaluation

    report = classification_report(
        y_test,
        predicted,
        digits=4
    )

    matrix = confusion_matrix(
        y_test,
        predicted
    )

    auc = roc_auc_score(y_test, p)

    # Print results

    print(comparison.to_string(index=False))

    print("Winner:", winner)

    print("Threshold:", threshold)

    print("ROC AUC:", round(auc, 4))

    print(report)

    print(matrix)

    # Create folders

    MODEL.parent.mkdir(exist_ok=True)

    REPORTS.mkdir(exist_ok=True)

    # Save comparison

    comparison.to_csv(
        REPORTS / "comparison.csv",
        index=False
    )

    # Save example customers

    X_test.head(5).to_csv(
        REPORTS / "example_customers.csv",
        index=False
    )

    # Save trained model and metrics

    bundle = {
        "model": best_model,
        "name": winner,
        "threshold": threshold,
        "comparison": comparison,
        "report": report,
        "matrix": matrix,
        "auc": auc
    }

    joblib.dump(bundle, MODEL)

    return bundle


if __name__ == "__main__":

    train()
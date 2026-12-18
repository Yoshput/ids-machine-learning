"""
Implementasi Ulang: Understanding Intrusion Detection with Machine Learning
Referensi Kaggle: https://www.kaggle.com/code/anirudh257/understanding-intrusion-detection
Dataset: https://www.kaggle.com/datasets/what0919/intrusion-detection (Train_data.csv, test_data.csv)

Catatan kompatibilitas scikit-learn modern:
- AdaBoostClassifier: `base_estimator` -> `estimator`
- RandomForestClassifier / ExtraTreesClassifier / GradientBoostingClassifier: `max_features='auto'` -> `'sqrt'`
- GradientBoostingClassifier: `loss='deviance'` -> `'log_loss'`
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    AdaBoostClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score

warnings.filterwarnings("ignore")


def load_data(data_dir="data"):
    train_path = os.path.join(data_dir, "Train_data.csv")
    test_path = os.path.join(data_dir, "test_data.csv")

    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di '{data_dir}/'. "
            "Unduh Train_data.csv dan test_data.csv dari "
            "https://www.kaggle.com/datasets/what0919/intrusion-detection"
        )

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    if "Unnamed: 0" in df_test.columns:
        df_test = df_test.drop("Unnamed: 0", axis=1)

    return df_train, df_test


def preprocess(df_train, df_test):
    X_train = df_train.drop("xAttack", axis=1)
    Y_train = df_train["xAttack"].copy()
    X_test = df_test.drop("xAttack", axis=1)
    Y_test = df_test["xAttack"].copy()

    # Encode categorical column protocol_type and target xAttack consistently
    le_proto = preprocessing.LabelEncoder()
    X_train["protocol_type"] = le_proto.fit_transform(X_train["protocol_type"])
    X_test["protocol_type"] = le_proto.transform(X_test["protocol_type"])

    le_target = preprocessing.LabelEncoder()
    y_train = le_target.fit_transform(Y_train)
    y_test = le_target.transform(Y_test)

    # Drop zero-std feature
    if "num_outbound_cmds" in X_train.columns:
        X_train = X_train.drop(["num_outbound_cmds"], axis=1)
        X_test = X_test.drop(["num_outbound_cmds"], axis=1)

    return X_train, y_train, X_test, y_test, le_target.classes_


def build_models(random_state=42):
    return {
        "LinearRegression": LinearRegression(),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(), n_estimators=100, learning_rate=1.0, random_state=random_state
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=10, criterion="entropy", max_features="sqrt", bootstrap=True, random_state=random_state
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=10, criterion="gini", max_features="sqrt", bootstrap=False, random_state=random_state
        ),
        "GradientBoost": GradientBoostingClassifier(
            loss="log_loss", learning_rate=0.1, n_estimators=200, max_features="sqrt", random_state=random_state
        ),
    }


def evaluate_stage(models, X_tr, y_tr, X_te, y_te, stage_name):
    print(f"\n=== {stage_name} (Features: {X_tr.shape[1]}) ===")
    scores = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        score = model.score(X_te, y_te)
        scores[name] = score
        print(f"  {name:18s}: {score:.4f}")
    return scores


def main():
    df_train, df_test = load_data("data")
    print(f"Train shape: {df_train.shape}, Test shape: {df_test.shape}")
    X_train, y_train, X_test, y_test, classes = preprocess(df_train, df_test)
    print(f"Attack classes: {list(classes)}")

    # Stage 1: All 40 features
    models_1 = build_models()
    scores_1 = evaluate_stage(models_1, X_train, y_train, X_test, y_test, "Stage 1: Baseline (40 Features)")

    # Stage 2: Drop 9 low-std features (31 features)
    stdrop_list = [
        "urgent", "num_shells", "root_shell", "num_failed_logins",
        "num_access_files", "dst_host_srv_diff_host_rate",
        "diff_srv_rate", "dst_host_diff_srv_rate", "wrong_fragment",
    ]
    X_train_std = X_train.drop([c for c in stdrop_list if c in X_train.columns], axis=1)
    X_test_std = X_test.drop([c for c in stdrop_list if c in X_test.columns], axis=1)
    models_2 = {k: v for k, v in build_models().items() if k != "LinearRegression"}
    scores_2 = evaluate_stage(models_2, X_train_std, y_train, X_test_std, y_test, "Stage 2: Low-Std Dropped (31 Features)")

    # Ensemble feature selection: top 12 from each tree ensemble
    feature_df = pd.DataFrame({
        "features": X_train.columns.values,
        "AdaBoost": models_1["AdaBoost"].feature_importances_,
        "RandomForest": models_1["RandomForest"].feature_importances_,
        "ExtraTree": models_1["ExtraTrees"].feature_importances_,
        "GradientBoost": models_1["GradientBoost"].feature_importances_,
    })
    top_features = pd.concat([
        feature_df.nlargest(12, col)[["features"]]
        for col in ["AdaBoost", "ExtraTree", "GradientBoost", "RandomForest"]
    ]).drop_duplicates()["features"].tolist()

    X_train_ens = X_train[top_features]
    X_test_ens = X_test[top_features]

    # Stage 3: Drop highly correlated features -> 19 features
    corr_drop = [c for c in ["flag", "dst_host_serror_rate", "serror_rate"] if c in X_train_ens.columns]
    X_train_final = X_train_ens.drop(corr_drop, axis=1)
    X_test_final = X_test_ens.drop(corr_drop, axis=1)

    models_3 = build_models()
    models_3["MLP"] = MLPClassifier(hidden_layer_sizes=(1000, 300, 300), solver="adam", shuffle=False, tol=1e-4, random_state=42)
    scores_3 = evaluate_stage(models_3, X_train_final, y_train, X_test_final, y_test, "Stage 3: Final Selected Features")

    # Detailed report on strongest tree model
    best_name = max([k for k in scores_3 if k != "LinearRegression"], key=lambda k: scores_3[k])
    y_pred = models_3[best_name].predict(X_test_final)
    print(f"\nBest Final Model: {best_name} (Accuracy: {accuracy_score(y_test, y_pred):.4f})")
    print(classification_report(y_test, y_pred, target_names=[str(c) for c in classes]))

    # Plot comparison chart
    os.makedirs("outputs", exist_ok=True)
    df_res = pd.DataFrame(list(scores_3.items()), columns=["Model", "Score"])
    ax = df_res.plot(x="Model", y="Score", kind="bar", figsize=(9, 5), legend=False, grid=True, title="Final Model Comparison (Selected Features)")
    ax.set_ylabel("Score / Accuracy")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "final_model_accuracy.png"), dpi=150)
    print("Chart saved to outputs/final_model_accuracy.png")


if __name__ == "__main__":
    main()

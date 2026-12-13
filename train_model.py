"""
train_model.py - trains and evaluates the AI Fake News Detector.

Run from the project folder:
    python train_model.py

This script is the command-line version of notebooks/fake_news_detection.ipynb.
Both use the same preprocessing (src/preprocessing.py), the same cleaning
order, the same split and the same pipeline settings, and save the same files.

What it does, step by step:
  1. Loads data/Fake.csv and data/True.csv (ISOT Fake News Dataset)
  2. Inspects the structure (shape, columns, missing values, duplicates)
  3. Merges both files and creates the label   (1 = FAKE, 0 = REAL)
  4. Combines title + text, removes missing / too-short / conflicting / duplicate articles
  5. Splits into train (80%) / test (20%) with stratification
  6. Builds a Pipeline: preprocessing -> TF-IDF -> Logistic Regression
  7. Runs 5-fold cross-validation on the TRAINING set only
  8. Trains on the training set, evaluates on the untouched test set
  9. Runs a "shortcut audit" (what happens if Reuters signatures are left in)
 10. Saves the pipeline (models/) and all results/figures (results/)

No number shown in the app is typed by hand: every metric comes from this script.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import sklearn  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer  # noqa: E402

from src.preprocessing import clean_text, clean_texts, raw_light_clean  # noqa: E402

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = MODEL_DIR / "fake_news_pipeline.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.20
MIN_WORDS = 25  # articles shorter than this (after cleaning) are dropped

# Presentation colours (red / dark navy)
NAVY = "#0B1F3A"
RED = "#D7263D"
LIGHT = "#F4F6FA"

LABEL_NAMES = {0: "REAL", 1: "FAKE"}


def banner(msg: str) -> None:
    print("\n" + "=" * 70 + f"\n{msg}\n" + "=" * 70)


# ---------------------------------------------------------------------------
# 1-2. Load and inspect
# ---------------------------------------------------------------------------
def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    fake_path, true_path = DATA_DIR / "Fake.csv", DATA_DIR / "True.csv"
    missing = [p.name for p in (fake_path, true_path) if not p.exists()]
    if missing:
        print(
            f"\n[ERROR] Missing dataset file(s) in {DATA_DIR}: {', '.join(missing)}\n"
            "Download the ISOT Fake News Dataset (Fake.csv and True.csv) and place both\n"
            "files in the data/ folder. See README.md, section 'Getting the dataset'."
        )
        sys.exit(1)

    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)

    required = {"title", "text"}
    for name, df in (("Fake.csv", fake), ("True.csv", true)):
        if not required.issubset(df.columns):
            print(f"[ERROR] {name} must contain the columns {sorted(required)}; found {list(df.columns)}")
            sys.exit(1)
    return fake, true


def inspect(name: str, df: pd.DataFrame) -> dict:
    info = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_texts": int(df["text"].duplicated().sum()),
        "empty_texts": int((df["text"].fillna("").str.strip() == "").sum()),
    }
    if "subject" in df.columns:
        info["subjects"] = {k: int(v) for k, v in df["subject"].value_counts().items()}
    print(f"\n{name}: {info['rows']:,} rows | columns = {info['columns']}")
    print(f"  missing values : {info['missing_values']}")
    print(f"  duplicate rows : {info['duplicate_rows']:,} | duplicate texts: {info['duplicate_texts']:,}"
          f" | empty texts: {info['empty_texts']:,}")
    if "subjects" in info:
        print(f"  subjects       : {info['subjects']}")
    return info


# ---------------------------------------------------------------------------
# 3-4. Merge, label, clean
# ---------------------------------------------------------------------------
def build_dataframe(fake: pd.DataFrame, true: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    fake = fake.copy()
    true = true.copy()
    fake["label"] = 1  # FAKE
    true["label"] = 0  # REAL
    fake["source_file"] = "Fake.csv"
    true["source_file"] = "True.csv"
    fake["row_id"] = np.arange(len(fake))
    true["row_id"] = np.arange(len(true))

    df = pd.concat([fake, true], ignore_index=True)
    steps = {"merged_rows": int(len(df))}

    # Missing values
    df = df.dropna(subset=["title", "text"])
    steps["after_dropping_missing"] = int(len(df))

    # The model input is title + body. The 'subject' and 'date' columns are NOT
    # used: 'subject' takes completely different values for each class, so it
    # would leak the label.
    df["content"] = (df["title"].astype(str).str.strip() + ". " + df["text"].astype(str).str.strip())
    df["clean"] = df["content"].map(clean_text)
    df["n_words"] = df["clean"].str.split().str.len()

    # Too short (e.g. fake rows with an empty body, only a headline)
    df = df[df["n_words"] >= MIN_WORDS]
    steps["after_dropping_short_texts"] = int(len(df))

    # Conflicting labels: the same cleaned text present in BOTH files.
    # This must be checked BEFORE deduplication, otherwise drop_duplicates
    # would silently keep one copy and hide the conflict.
    n_labels = df.groupby("clean")["label"].transform("nunique")
    df = df[n_labels == 1]
    steps["after_dropping_conflicts"] = int(len(df))

    # Duplicates: identical cleaned text appearing more than once (same label)
    df = df.drop_duplicates(subset="clean", keep="first")
    steps["after_dropping_duplicates"] = int(len(df))

    df = df.reset_index(drop=True)
    return df, steps


# ---------------------------------------------------------------------------
# 6. Pipeline
# ---------------------------------------------------------------------------
def make_pipeline(preprocessor=clean_texts) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", FunctionTransformer(preprocessor, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",  # remove very common words (the, and, of ...)
                    ngram_range=(1, 2),    # single words + pairs of words
                    max_features=50_000,   # keep the 50k most frequent terms
                    min_df=3,              # ignore terms seen in fewer than 3 articles
                    max_df=0.90,           # ignore terms in more than 90% of articles
                    sublinear_tf=True,     # use 1 + log(tf): dampens very repeated words
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    solver="liblinear",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_confusion(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("navyred", [LIGHT, NAVY])
    ax.imshow(cm, cmap=cmap)
    labels = ["REAL", "FAKE"]
    ax.set_xticks([0, 1], labels=[f"Predicted\n{l}" for l in labels])
    ax.set_yticks([0, 1], labels=[f"Actual\n{l}" for l in labels])
    names = [["True Negative\n(real kept as real)", "False Positive\n(real flagged fake)"],
             ["False Negative\n(fake missed)", "True Positive\n(fake caught)"]]
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else NAVY
            ax.text(j, i - 0.08, f"{cm[i, j]:,}", ha="center", va="center", fontsize=16,
                    fontweight="bold", color=RED if i != j else color)
            ax.text(j, i + 0.22, names[i][j], ha="center", va="center", fontsize=7, color=color)
    ax.set_title("Confusion Matrix - held-out test set", color=NAVY, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_class_distribution(counts: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=150)
    names = list(counts.keys())
    vals = list(counts.values())
    bars = ax.bar(names, vals, color=[NAVY, RED], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Articles")
    ax.set_title("Class distribution after cleaning", color=NAVY, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    banner("1-2. LOADING AND INSPECTING THE DATASET")
    fake, true = load_dataset()
    raw_info = {"Fake.csv": inspect("Fake.csv", fake), "True.csv": inspect("True.csv", true)}

    leakage_notes = []
    if "subject" in fake.columns and "subject" in true.columns:
        overlap = set(fake["subject"].unique()) & set(true["subject"].unique())
        note = (f"'subject' values shared by both classes: {sorted(overlap) or 'none'} -> "
                "the column alone separates the classes, so it is excluded from the model.")
        print("\n[Leakage check] " + note)
        leakage_notes.append(note)
    reuters_share = float(true["text"].astype(str).str.contains(r"\(Reuters\)").mean())
    note = (f"{reuters_share:.1%} of True.csv articles contain the '(Reuters)' dateline -> "
            "removed from both classes during preprocessing.")
    print("[Leakage check] " + note)
    leakage_notes.append(note)

    banner("3-4. MERGING, LABELLING AND CLEANING")
    df, steps = build_dataframe(fake, true)
    for k, v in steps.items():
        print(f"  {k:<30} {v:>7,}")
    counts = {LABEL_NAMES[k]: int(v) for k, v in df["label"].value_counts().sort_index().items()}
    total = sum(counts.values())
    print(f"\n  Class counts: {counts}  ->  REAL {counts['REAL']/total:.1%} / FAKE {counts['FAKE']/total:.1%}")

    banner("5. STRATIFIED TRAIN / TEST SPLIT")
    idx_train, idx_test = train_test_split(
        df.index.values, test_size=TEST_SIZE, stratify=df["label"], random_state=RANDOM_STATE
    )
    X_train = df.loc[idx_train, "content"].to_numpy(dtype=object)
    y_train = df.loc[idx_train, "label"].to_numpy(dtype=int)
    X_test = df.loc[idx_test, "content"].to_numpy(dtype=object)
    y_test = df.loc[idx_test, "label"].to_numpy(dtype=int)
    print(f"  train: {len(X_train):,}  |  test: {len(X_test):,}")
    print("  The TF-IDF vocabulary/IDF weights are learned inside the Pipeline from the")
    print("  training data only, so no information from the test set leaks into training.")

    banner("6-7. 5-FOLD CROSS-VALIDATION (training set only)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_res = cross_validate(make_pipeline(), X_train, y_train, cv=cv,
                            scoring=["accuracy", "f1"], n_jobs=2)
    cv_summary = {
        "folds": 5,
        "accuracy_mean": float(cv_res["test_accuracy"].mean()),
        "accuracy_std": float(cv_res["test_accuracy"].std()),
        "f1_mean": float(cv_res["test_f1"].mean()),
        "f1_std": float(cv_res["test_f1"].std()),
    }
    print(f"  accuracy {cv_summary['accuracy_mean']:.4f} +/- {cv_summary['accuracy_std']:.4f} | "
          f"F1 {cv_summary['f1_mean']:.4f} +/- {cv_summary['f1_std']:.4f}")

    banner("8. TRAINING FINAL MODEL AND EVALUATING ON THE TEST SET")
    pipe = make_pipeline()
    t_fit = time.time()
    pipe.fit(X_train, y_train)
    fit_seconds = time.time() - t_fit

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report_dict = classification_report(y_test, y_pred, target_names=["REAL", "FAKE"],
                                        output_dict=True, digits=4)
    report_txt = classification_report(y_test, y_pred, target_names=["REAL", "FAKE"], digits=4)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_fake": float(precision_score(y_test, y_pred, pos_label=1)),
        "recall_fake": float(recall_score(y_test, y_pred, pos_label=1)),
        "f1_fake": float(f1_score(y_test, y_pred, pos_label=1)),
        "precision_macro": float(report_dict["macro avg"]["precision"]),
        "recall_macro": float(report_dict["macro avg"]["recall"]),
        "f1_macro": float(report_dict["macro avg"]["f1-score"]),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }
    print(report_txt)
    print(f"  Confusion matrix [[TN FP] [FN TP]]: {cm.tolist()}")
    print(f"  ROC-AUC: {metrics['roc_auc']:.4f} | fit time: {fit_seconds:.1f}s")

    # Most influential words (model coefficients)
    vec = pipe.named_steps["tfidf"]
    coefs = pipe.named_steps["clf"].coef_[0]
    feats = vec.get_feature_names_out()
    order = np.argsort(coefs)
    top_real = [{"term": feats[i], "weight": float(coefs[i])} for i in order[:20]]
    top_fake = [{"term": feats[i], "weight": float(coefs[i])} for i in order[::-1][:20]]

    banner("9. SHORTCUT AUDIT - same model WITHOUT removing Reuters signatures")
    audit_pipe = make_pipeline(preprocessor=raw_light_clean)
    audit_pipe.fit(X_train, y_train)
    audit_pred = audit_pipe.predict(X_test)
    a_feats = audit_pipe.named_steps["tfidf"].get_feature_names_out()
    a_coefs = audit_pipe.named_steps["clf"].coef_[0]
    a_top_real = [a_feats[i] for i in np.argsort(a_coefs)[:10]]
    audit = {
        "accuracy_without_shortcut_removal": float(accuracy_score(y_test, audit_pred)),
        "f1_fake_without_shortcut_removal": float(f1_score(y_test, audit_pred)),
        "top_real_terms_without_shortcut_removal": a_top_real,
        "explanation": ("Same split, same TF-IDF + Logistic Regression settings, but the text is only "
                        "lowercased. Compare the top REAL terms: the source signature dominates."),
    }
    print(f"  accuracy WITHOUT shortcut removal: {audit['accuracy_without_shortcut_removal']:.4f}")
    print(f"  accuracy WITH shortcut removal   : {metrics['accuracy']:.4f}  (deployed model)")
    print(f"  top REAL terms without removal   : {a_top_real}")

    banner("10. SAVING MODEL AND RESULTS")
    joblib.dump(pipe, MODEL_PATH, compress=3)
    print(f"  model   -> {MODEL_PATH.relative_to(ROOT)}  ({MODEL_PATH.stat().st_size/1e6:.1f} MB)")

    plot_confusion(cm, RESULTS_DIR / "confusion_matrix.png")
    plot_class_distribution(counts, RESULTS_DIR / "class_distribution.png")

    # Index of test articles, so the app can show genuine held-out examples
    test_rows = df.loc[idx_test, ["source_file", "row_id", "label"]].copy()
    test_rows["model_prediction"] = y_pred
    test_rows["prob_fake"] = np.round(y_proba, 4)
    test_rows.to_csv(RESULTS_DIR / "test_set_index.csv", index=False)

    results = {
        "project": "AI Fake News Detector",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
        "dataset": {
            "name": "ISOT Fake News Dataset (Fake.csv + True.csv)",
            "raw": raw_info,
            "cleaning_steps": steps,
            "class_counts": counts,
            "min_words": MIN_WORDS,
            "leakage_notes": leakage_notes,
        },
        "split": {"test_size": TEST_SIZE, "stratified": True, "random_state": RANDOM_STATE,
                  "train_size": int(len(X_train)), "test_size_n": int(len(X_test)),
                  "test_class_counts": {LABEL_NAMES[k]: int(v) for k, v in
                                        zip(*np.unique(y_test, return_counts=True))}},
        "model": {
            "pipeline": "clean_text -> TfidfVectorizer -> LogisticRegression",
            "tfidf": {"stop_words": "english", "ngram_range": [1, 2], "max_features": 50000,
                      "min_df": 3, "max_df": 0.9, "sublinear_tf": True,
                      "vocabulary_size": int(len(feats))},
            "logistic_regression": {"C": 1.0, "max_iter": 1000, "solver": "liblinear"},
            "positive_class": "FAKE (label 1)",
            "fit_seconds": round(fit_seconds, 1),
        },
        "cross_validation": cv_summary,
        "test_metrics": metrics,
        "confusion_matrix": {"labels": ["REAL", "FAKE"], "matrix": cm.tolist(),
                             "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                             "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "classification_report": report_dict,
        "classification_report_text": report_txt,
        "top_terms": {"fake": top_fake, "real": top_real},
        "shortcut_audit": audit,
    }
    with open(RESULTS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("  results -> results/evaluation_metrics.json, confusion_matrix.png, "
          "class_distribution.png, test_set_index.csv")
    print(f"\nDone in {time.time() - t0:.0f}s. Launch the app with:  streamlit run app.py")


if __name__ == "__main__":
    matplotlib.use("Agg")  # no display needed when run as a script
    main()

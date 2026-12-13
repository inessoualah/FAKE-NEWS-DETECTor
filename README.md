# AI FAKE NEWS DETECTOR
### Can AI distinguish facts from fiction?

A lightweight, working fake news classifier built with **TF-IDF + Logistic Regression**. It is trained on the **ISOT Fake News Dataset** and presented in a **Streamlit** web app with a news-verification visual identity (dark navy, red, white, light grey; navy = REAL, red = FAKE).

> **AI predictions are not proof of truth. Always verify important claims using reliable sources.**
> The model detects *writing patterns* learned from its training data. It does **not** check facts.

---

## 1. Actual results (held-out test set)

These results come from the last run of `notebooks/fake_news_detection.ipynb` and are stored in `results/evaluation_metrics.json`. The app reads them from that file. Running `train_model.py` gives identical numbers.

| Metric (positive class = FAKE) | Value |
|---|---|
| Articles after cleaning | 38,227 (REAL 20,924 / FAKE 17,303) |
| Train / test (stratified 80/20) | 30,581 / 7,646 |
| **Accuracy** | **98.29%** |
| Precision (FAKE) | 98.71% |
| Recall (FAKE) | 97.49% |
| F1-score (FAKE) | 98.10% |
| ROC-AUC | 0.9978 |
| 5-fold CV accuracy (training set only) | 98.19% (std 0.13%) |
| Confusion matrix | TN 4,141, FP 44, FN 87, TP 3,374 |
| Headlines only (same test articles) | 83.25% |

**Shortcut audit:** the same model trained *without* removing the "(Reuters)" signature reaches 98.90%, and its top "REAL" word is literally `reuters`. We keep the slightly lower but more honest model.

---

## 2. Project structure

```
fake_news_detector/
├── notebooks/
│   └── fake_news_detection.ipynb   # Complete, executed ML workflow (steps 1-14)
├── app.py                          # Streamlit app (detection, explanation, performance, about)
├── train_model.py                  # Same workflow as the notebook, as one command
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # Text cleaning + Reuters/source-signature removal
│   └── examples.py                 # The 3 demo texts (fictional, written for this project)
├── data/
│   ├── Fake.csv                    # ISOT fake articles (23,481)
│   └── True.csv                    # ISOT real articles (21,417)
├── models/
│   └── fake_news_pipeline.joblib   # Trained pipeline: preprocessing + TF-IDF + LogReg
├── results/
│   ├── evaluation_metrics.json     # All metrics, counts, top words, audit
│   ├── confusion_matrix.png
│   ├── class_distribution.png
│   └── test_set_index.csv          # Which articles are in the test split (+ model output)
├── .streamlit/config.toml          # App colour theme
├── requirements.txt
├── README.md
└── PRESENTATION_GUIDE.md           # Demo script, theory, Q&A
```

| File | Purpose |
|---|---|
| `notebooks/fake_news_detection.ipynb` | The main ML deliverable: load, inspect, clean, label, preprocess, split, TF-IDF, train, evaluate, save, test, with explanations and real outputs. |
| `train_model.py` | Command-line version of the notebook. Useful for a quick retrain (`python train_model.py`). It writes the same files. |
| `src/preprocessing.py` | `clean_text()` is defined **once** and used by the notebook, the script **and** (inside the saved pipeline) the app. |
| `models/fake_news_pipeline.joblib` | The trained model. The app loads it once and never retrains at start-up. |
| `results/evaluation_metrics.json` | The only source of the numbers and charts shown in the app. |
| `app.py` | The interface. Every prediction is a live `pipeline.predict_proba()` call. |

---

## 3. Getting the dataset

`data/Fake.csv` and `data/True.csv` are included. To download them yourself, the dataset is available from:
- the ISOT Research Lab website at the University of Victoria (search for "ISOT Fake News Dataset")
- Kaggle: **https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset**

Both files have the columns `title, text, subject, date`. The included copy was checked against the published figures: 23,481 fake and 21,417 real rows, same columns and subject categories.

---

## 4. How to run (exact commands)

Open a terminal **inside the `fake_news_detector` folder**.

**1. Install (once)**

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```
macOS / Linux / Ubuntu:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**2. Train with the notebook (recommended)**

Interactive, cell by cell:
```bash
jupyter notebook notebooks/fake_news_detection.ipynb
```
Then *Kernel → Restart Kernel and Run All Cells* (about 3 minutes).

Or execute the whole notebook from the terminal and save its outputs:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/fake_news_detection.ipynb
```
Alternative (same result, no notebook): `python train_model.py`

**3. Launch the app**
```bash
streamlit run app.py
```
The browser opens at **http://localhost:8501**. Stop the app with `Ctrl + C`.

> **Retrain once on your own laptop before the presentation.** The included `.joblib` was created with scikit-learn 1.9.1 (Python 3.13). If your version is different, the app shows a warning or cannot load the model. Re-running the notebook (or `train_model.py`) fixes this and regenerates every result file.

---

## 5. What was verified

| Check | Result |
|---|---|
| Dataset row counts | Fake.csv 23,481, True.csv 21,417, no NaN values, 630 fake rows with empty body |
| Label convention | `1 = FAKE` (Fake.csv), `0 = REAL` (True.csv) in the notebook, script and app; `pipeline.classes_ == [0, 1]` |
| Conflicting labels | Checked **before** deduplication: 0 texts appear with both labels |
| Duplicates | Removed before the split → 0 identical articles in both train and test (asserted in the notebook) |
| Vectorizer leakage | TF-IDF is a step inside the Pipeline, fitted on training data only (and refitted per fold in CV) |
| Test set | Used once, after training. All metrics come from `predict` / `predict_proba` on it |
| Notebook vs script | Same settings (asserted), identical metrics, vocabulary and coefficients |
| Saved model | Reloaded from disk, identical predictions on all 7,646 test articles |
| App | Loads the model; 3 examples, 2 random test-article buttons, Detect, Clear, Clear history, 4 tabs, empty/short-input validation all tested; displayed metrics match `evaluation_metrics.json` |

Known remaining weakness: 32 of the 7,646 test articles (0.42%) share a title with a training article but have different body text (near-duplicates).

---

## 6. How the pipeline works

```
News input → Preprocessing → TF-IDF Vectorization → Logistic Regression → Prediction → Visualization
```

1. Merge `Fake.csv` (label 1) and `True.csv` (label 0) → 44,898 articles. Input = `title + ". " + text`. `subject` and `date` are **excluded** (`subject` values never overlap between classes and would leak the label).
2. Drop missing values (none) and texts under 25 words after cleaning → 44,048.
3. Drop texts present with both labels (0), then duplicate texts → **38,227**.
4. Stratified 80/20 split, `random_state=42`.
5. Preprocessing: remove the Reuters dateline / mentions, URLs, Twitter handles, image credits; normalise apostrophes; lowercase; letters only.
6. TF-IDF: `stop_words="english"`, `ngram_range=(1,2)`, `max_features=50000`, `min_df=3`, `max_df=0.9`, `sublinear_tf=True`.
7. Logistic Regression: `C=1.0`, `max_iter=1000`, `solver="liblinear"`. Decision: P(FAKE) ≥ 0.5 → FAKE.

---

## 7. Common problems

| Problem | Fix |
|---|---|
| `Missing dataset file(s)` / `FileNotFoundError` | Put `Fake.csv` and `True.csv` in `data/`. |
| App says model not found / cannot be loaded | Re-run the notebook or `python train_model.py`. |
| `streamlit` or `jupyter`: command not found | Activate the virtual environment, or use `python -m streamlit run app.py` / `python -m notebook`. |
| `ModuleNotFoundError: src` | Run commands from inside the `fake_news_detector` folder (the notebook finds the folder automatically). |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |
| Random test-article buttons greyed out | `data/*.csv` or `results/test_set_index.csv` is missing. Add the data and retrain. |

---

## 8. Limitations

- The model detects **style, not truth**. A false claim written in neutral agency style is classified REAL (Example 3 in the app).
- "REAL" = Reuters style, "FAKE" = a set of flagged sites, 2016–2017, mostly US politics, English only. Expect lower performance on other sources, topics, periods or languages.
- Headlines and short texts are much less reliable (83.25% on headlines only).

"""
app.py - Streamlit interface of the AI Fake News Detector.

Run from the project folder (after training with the notebook or train_model.py):
    streamlit run app.py

Every prediction on this page is computed by the trained pipeline saved in
models/fake_news_pipeline.joblib (preprocessing + TF-IDF + Logistic Regression),
and every metric/chart on the "Model Performance" tab is read from
results/evaluation_metrics.json. Nothing is hard-coded.
"""

from __future__ import annotations

import html
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.examples import EXAMPLES  # noqa: E402
from src.preprocessing import clean_text  # noqa: E402

MODEL_PATH = ROOT / "models" / "fake_news_pipeline.joblib"
METRICS_PATH = ROOT / "results" / "evaluation_metrics.json"
TEST_INDEX_PATH = ROOT / "results" / "test_set_index.csv"
DATA_DIR = ROOT / "data"

# Visual identity: dark navy, red, white, light grey
NAVY = "#0B1F3A"      # REAL / trust / masthead
NAVY_SOFT = "#2C4468"
RED = "#C8102E"       # FAKE / alert
WHITE = "#FFFFFF"
GREY_BG = "#F3F5F8"
GREY_LINE = "#D9DEE6"
GREY_TEXT = "#5B677A"

MIN_WORDS_HARD = 8     # below this we refuse to predict
MIN_WORDS_SOFT = 40    # below this we warn that the input is short
DISCLAIMER = "AI predictions are not proof of truth. Always verify important claims using reliable sources."

st.set_page_config(page_title="AI Fake News Detector", layout="wide", initial_sidebar_state="collapsed")

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<style>
html, body, p, li, label, .stMarkdown {{
    font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
}}
.block-container {{ padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1200px; }}
h1, h2, h3, h4 {{ color: {NAVY}; font-weight: 700; letter-spacing: .2px; }}

/* Masthead */
.masthead {{ background: {NAVY}; border-radius: 6px 6px 0 0; padding: 26px 30px 22px; }}
.masthead .kicker {{ display: inline-block; background: {RED}; color: {WHITE}; font-size: 12px; font-weight: 700;
        letter-spacing: 2px; padding: 3px 10px; border-radius: 2px; }}
.masthead .title {{ color: {WHITE}; font-size: 44px; font-weight: 800; line-height: 1.05; margin-top: 12px;
        letter-spacing: .5px; }}
.masthead .title span {{ color: {RED}; }}
.masthead .subtitle {{ color: #C9D2E0; font-size: 17px; margin-top: 8px; }}
.strap {{ background: {WHITE}; border: 1px solid {GREY_LINE}; border-top: 4px solid {RED}; border-radius: 0 0 6px 6px;
        padding: 9px 30px; color: {GREY_TEXT}; font-size: 13.5px; margin-bottom: 18px; }}
.strap b {{ color: {NAVY}; }}

/* Section label */
.label {{ color: {GREY_TEXT}; font-size: 12px; font-weight: 700; letter-spacing: 1.6px; text-transform: uppercase;
        margin: 6px 0 6px; }}

/* Cards and metrics */
.card {{ background: {WHITE}; border: 1px solid {GREY_LINE}; border-radius: 6px; padding: 16px 18px; margin-bottom: 12px; }}
.card h4 {{ margin: 0 0 6px; font-size: 17px; }}
.card p, .card li {{ color: #2E3A4D; font-size: 15px; line-height: 1.55; }}
.metric {{ background: {WHITE}; border: 1px solid {GREY_LINE}; border-top: 4px solid {NAVY}; border-radius: 6px;
        padding: 14px 16px; text-align: center; height: 100%; }}
.metric .v {{ font-size: 32px; font-weight: 800; color: {NAVY}; line-height: 1.15; }}
.metric .l {{ color: {GREY_TEXT}; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; }}
.metric .d {{ color: {GREY_TEXT}; font-size: 12.5px; margin-top: 4px; }}
.metric.red {{ border-top-color: {RED}; }}
.metric.red .v {{ color: {RED}; }}

/* Verdict: REAL = navy on white, FAKE = white on red */
.verdict {{ border-radius: 6px; padding: 18px 22px; margin-bottom: 12px; }}
.verdict .k {{ font-size: 12px; font-weight: 700; letter-spacing: 2px; }}
.verdict .big {{ font-size: 50px; font-weight: 800; line-height: 1; margin: 6px 0 8px; letter-spacing: 1px; }}
.verdict .small {{ font-size: 15px; line-height: 1.5; }}
.verdict.fake {{ background: {RED}; color: {WHITE}; }}
.verdict.real {{ background: {WHITE}; color: {NAVY}; border: 2px solid {NAVY}; border-left: 12px solid {NAVY}; }}
.verdict.fake .k {{ color: #FFD9DE; }}
.verdict.real .k {{ color: {GREY_TEXT}; }}

.notice {{ background: {WHITE}; border: 1px solid {GREY_LINE}; border-left: 6px solid {RED}; border-radius: 6px;
        padding: 11px 16px; color: {NAVY}; font-weight: 600; margin: 10px 0; }}
.modelinfo {{ color: {GREY_TEXT}; font-size: 13px; margin-top: 4px; }}

/* Pipeline */
.pipe {{ display: flex; gap: 8px; align-items: stretch; flex-wrap: wrap; margin: 6px 0 16px; }}
.pipe .step {{ flex: 1; min-width: 140px; background: {WHITE}; border: 1px solid {GREY_LINE}; border-top: 4px solid {NAVY};
        border-radius: 6px; padding: 12px; }}
.pipe .step.last {{ border-top-color: {RED}; }}
.pipe .step .n {{ color: {RED}; font-weight: 800; font-size: 13px; letter-spacing: 1px; }}
.pipe .step .t {{ color: {NAVY}; font-weight: 700; font-size: 16px; margin-top: 2px; }}
.pipe .step .s {{ color: {GREY_TEXT}; font-size: 13px; }}
.pipe .arrow {{ display: flex; align-items: center; color: {GREY_TEXT}; font-size: 20px; }}
.chip {{ display: inline-block; background: {WHITE}; border: 1px solid {GREY_LINE}; color: {NAVY}; border-radius: 3px;
        padding: 1px 8px; margin: 2px; font-size: 13px; }}
.footer {{ text-align: center; color: {GREY_TEXT}; font-size: 12.5px; margin-top: 28px; border-top: 1px solid {GREY_LINE};
        padding-top: 12px; }}

/* Tabs */
div[data-testid="stTabs"] button p {{ font-size: 15px; font-weight: 700; letter-spacing: .6px; text-transform: uppercase; }}
textarea {{ font-size: 15px !important; background: {WHITE} !important; }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Loading the model and results (cached: loaded once, not at every click)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained model...")
def load_model():
    if not MODEL_PATH.exists():
        return None, f"Model file not found: {MODEL_PATH.relative_to(ROOT)}"
    try:
        import joblib

        return joblib.load(MODEL_PATH), None
    except Exception as exc:  # e.g. scikit-learn version mismatch
        return None, f"The model file could not be loaded ({type(exc).__name__}: {exc})"


@st.cache_data(show_spinner=False)
def load_metrics():
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner="Loading held-out test articles...")
def load_test_articles():
    """Held-out test-set articles (never seen during training), for live demos."""
    paths = [DATA_DIR / "Fake.csv", DATA_DIR / "True.csv", TEST_INDEX_PATH]
    if not all(p.exists() for p in paths):
        return None
    try:
        idx = pd.read_csv(TEST_INDEX_PATH)
        frames = {"Fake.csv": pd.read_csv(DATA_DIR / "Fake.csv"), "True.csv": pd.read_csv(DATA_DIR / "True.csv")}
        rows = []
        for r in idx.itertuples(index=False):
            src = frames[r.source_file].iloc[int(r.row_id)]
            rows.append({"label": int(r.label),
                         "text": f"{str(src['title']).strip()}. {str(src['text']).strip()}"})
        return pd.DataFrame(rows)
    except Exception:
        return None


pipe, model_error = load_model()
metrics = load_metrics()


def predict(text: str) -> dict:
    proba = pipe.predict_proba([text])[0]
    classes = list(pipe.classes_)
    p_fake = float(proba[classes.index(1)])  # label 1 = FAKE
    p_real = float(proba[classes.index(0)])  # label 0 = REAL
    return {"label": "FAKE" if p_fake >= 0.5 else "REAL", "p_fake": p_fake, "p_real": p_real}


def explain(text: str, top_k: int = 8):
    """Words in THIS text that pushed the decision, using TF-IDF value x coefficient."""
    row = pipe[:-1].transform([text]).tocsr()  # preprocess + TF-IDF
    coefs = pipe.named_steps["clf"].coef_[0]
    names = pipe.named_steps["tfidf"].get_feature_names_out()
    idx, vals = row.indices, row.data
    if len(idx) == 0:
        return pd.DataFrame(columns=["term", "contribution"])
    df = pd.DataFrame({"term": names[idx], "contribution": vals * coefs[idx]})
    top_fake = df[df.contribution > 0].nlargest(top_k, "contribution")
    top_real = df[df.contribution < 0].nsmallest(top_k, "contribution")
    return pd.concat([top_fake, top_real]).sort_values("contribution")


def style_fig(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=46, b=10), paper_bgcolor=WHITE,
                      plot_bgcolor=WHITE, font=dict(color=NAVY, family="Inter, Segoe UI, Arial"),
                      title_font=dict(size=15), legend=dict(orientation="h", y=-0.15))
    fig.update_xaxes(gridcolor=GREY_LINE, zerolinecolor=GREY_LINE)
    fig.update_yaxes(gridcolor=GREY_LINE, zerolinecolor=GREY_LINE)
    return fig


PLOT_CFG = {"displayModeBar": False}

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("news_text", "")
ss.setdefault("source", "Custom text")
ss.setdefault("dataset_label", None)
ss.setdefault("result", None)
ss.setdefault("history", [])


def set_example(i: int):
    ex = EXAMPLES[i]
    ss.news_text = ex["text"]
    ss.source = ex["title"]
    ss.dataset_label = None
    ss.result = None


def set_test_article(label: int):
    arts = load_test_articles()
    if arts is None:
        return
    pool = arts[arts.label == label]
    row = pool.iloc[random.randrange(len(pool))]
    ss.news_text = row.text
    ss.source = f"Held-out test article from {'Fake.csv' if label == 1 else 'True.csv'}"
    ss.dataset_label = "FAKE" if label == 1 else "REAL"
    ss.result = None


def clear_all():
    ss.news_text = ""
    ss.source = "Custom text"
    ss.dataset_label = None
    ss.result = None


def on_text_edit():
    ss.source = "Custom text"
    ss.dataset_label = None


def run_detection():
    text = ss.news_text.strip()
    n = len(text.split())
    if not text:
        ss.result = {"error": "Please paste a news headline or article first."}
        return
    if n < MIN_WORDS_HARD:
        ss.result = {"error": f"The text is too short ({n} words). Please enter at least {MIN_WORDS_HARD} words."}
        return
    if len(clean_text(text).split()) < 3:
        ss.result = {"error": "After cleaning, almost no English words remain. The model was trained on English news."}
        return
    res = predict(text)
    res.update({"n_words": n, "source": ss.source, "dataset_label": ss.dataset_label, "text": text})
    ss.result = res
    snippet = text[:70] + ("..." if len(text) > 70 else "")
    ss.history.append({
        "#": len(ss.history) + 1,
        "Input": ss.source if ss.source != "Custom text" else f"Custom: {snippet}",
        "Words": n,
        "Prediction": res["label"],
        "P(FAKE)": round(res["p_fake"], 4),
        "P(REAL)": round(res["p_real"], 4),
        "Dataset label": ss.dataset_label or "-",
    })


# ---------------------------------------------------------------------------
# Masthead
# ---------------------------------------------------------------------------
strap = "Live demonstration &nbsp;|&nbsp; <b>TF-IDF + Logistic Regression</b> &nbsp;|&nbsp; ISOT Fake News Dataset"
if metrics:
    strap += (f" &nbsp;|&nbsp; Test accuracy <b>{metrics['test_metrics']['accuracy']:.2%}</b> on "
              f"{metrics['split']['test_size_n']:,} unseen articles")
st.markdown(
    f"""
<div class="masthead">
  <div class="kicker">NEWS VERIFICATION</div>
  <div class="title">AI FAKE NEWS <span>DETECTOR</span></div>
  <div class="subtitle">Artificial Intelligence for Fighting Online Misinformation &mdash; Can AI distinguish facts from fiction?</div>
</div>
<div class="strap">{strap}</div>
""",
    unsafe_allow_html=True,
)

if pipe is None:
    st.error(model_error)
    st.markdown(
        """
**How to fix it**

1. Make sure `data/Fake.csv` and `data/True.csv` exist (see README, *Getting the dataset*).
2. Train the model, either by running all cells of `notebooks/fake_news_detection.ipynb`
   or with the command:
   ```
   python train_model.py
   ```
3. Refresh this page (press **R**).

If the file exists but cannot be loaded, it was probably created with a different
scikit-learn version. Retrain it on this computer with one of the two methods above.
"""
    )
    st.stop()

if metrics and metrics.get("sklearn_version"):
    import sklearn

    if metrics["sklearn_version"] != sklearn.__version__:
        st.warning(f"The model was trained with scikit-learn {metrics['sklearn_version']} but this computer has "
                   f"{sklearn.__version__}. If predictions fail, retrain the model (notebook or train_model.py).")

tab_detect, tab_how, tab_perf, tab_about = st.tabs(["Live Detection", "How It Works", "Model Performance", "About"])

# ===========================================================================
# A + B. DETECTION + RESULTS
# ===========================================================================
with tab_detect:
    st.markdown('<div class="label">Demonstration examples (fictional texts written for this project)</div>',
                unsafe_allow_html=True)
    cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES):
        with cols[i]:
            st.button(ex["button"], key=f"ex_{i}", on_click=set_example, args=(i,), width="stretch",
                      help=ex["teaching_point"])

    test_articles_available = all(p.exists() for p in [DATA_DIR / "Fake.csv", DATA_DIR / "True.csv", TEST_INDEX_PATH])
    st.markdown('<div class="label">Real articles from the held-out test set (never seen in training)</div>',
                unsafe_allow_html=True)
    c1, c2, _ = st.columns(3)
    with c1:
        st.button("Random test article — True.csv", key="test_real", on_click=set_test_article, args=(0,),
                  disabled=not test_articles_available, width="stretch")
    with c2:
        st.button("Random test article — Fake.csv", key="test_fake", on_click=set_test_article, args=(1,),
                  disabled=not test_articles_available, width="stretch")

    st.markdown('<div class="label">News headline or article</div>', unsafe_allow_html=True)
    st.text_area("News text", key="news_text", height=220, on_change=on_text_edit, label_visibility="collapsed",
                 placeholder="Paste an English news article here (a full article works better than a headline).")
    st.caption(f"Source: {ss.source}  |  {len(ss.news_text.split())} words")

    b1, b2, _ = st.columns([1, 1, 2])
    with b1:
        st.button("Detect News", key="detect", type="primary", on_click=run_detection, width="stretch")
    with b2:
        st.button("Clear", key="clear", on_click=clear_all, width="stretch")

    res = ss.result
    if res and "error" in res:
        st.error(res["error"])
    elif res:
        st.markdown("---")
        left, right = st.columns([1.05, 1])
        with left:
            is_fake = res["label"] == "FAKE"
            conf = res["p_fake"] if is_fake else res["p_real"]
            meaning = ("The writing resembles the <b>fake</b> articles in the training data."
                       if is_fake else
                       "The writing resembles the <b>real</b> (news-agency) articles in the training data.")
            st.markdown(
                f"""<div class="verdict {'fake' if is_fake else 'real'}">
                <div class="k">MODEL PREDICTION &mdash; CLASSIFIED AS</div>
                <div class="big">{res['label']}</div>
                <div class="small">Model probability for this class: <b>{conf:.1%}</b><br>{meaning}</div>
                </div>""",
                unsafe_allow_html=True,
            )
            m1, m2 = st.columns(2)
            m1.markdown(f'<div class="metric"><div class="l">P(REAL)</div><div class="v">{res["p_real"]:.1%}</div></div>',
                        unsafe_allow_html=True)
            m2.markdown(f'<div class="metric red"><div class="l">P(FAKE)</div><div class="v">{res["p_fake"]:.1%}</div></div>',
                        unsafe_allow_html=True)

            fig = go.Figure()
            fig.add_bar(y=[""], x=[res["p_real"]], orientation="h", name="REAL", marker_color=NAVY,
                        text=[f"REAL {res['p_real']:.1%}" if res["p_real"] > 0.12 else ""], textposition="inside",
                        insidetextanchor="middle", textfont=dict(color=WHITE, size=14))
            fig.add_bar(y=[""], x=[res["p_fake"]], orientation="h", name="FAKE", marker_color=RED,
                        text=[f"FAKE {res['p_fake']:.1%}" if res["p_fake"] > 0.12 else ""], textposition="inside",
                        insidetextanchor="middle", textfont=dict(color=WHITE, size=14))
            fig.add_vline(x=0.5, line_dash="dash", line_color=GREY_TEXT, annotation_text="threshold 0.5",
                          annotation_position="top", annotation_font_color=GREY_TEXT)
            fig.update_layout(barmode="stack", showlegend=False, title="Probability bar")
            fig.update_xaxes(range=[0, 1.001], tickformat=".0%", dtick=0.25)
            st.plotly_chart(style_fig(fig, 165), width="stretch", config=PLOT_CFG)

            if metrics:
                st.markdown(
                    f'<div class="modelinfo">Model: TF-IDF ({metrics["model"]["tfidf"]["vocabulary_size"]:,} terms) + '
                    f'Logistic Regression, trained on {metrics["split"]["train_size"]:,} ISOT articles, test accuracy '
                    f'{metrics["test_metrics"]["accuracy"]:.2%}. Decision threshold: P(FAKE) &ge; 0.5.</div>',
                    unsafe_allow_html=True)

            if res.get("dataset_label"):
                ok = res["dataset_label"] == res["label"]
                st.info(f"Dataset label of this held-out article: {res['dataset_label']}. "
                        f"The model was {'correct' if ok else 'wrong'} on this article.")
            if res["n_words"] < MIN_WORDS_SOFT:
                st.warning(f"Short input ({res['n_words']} words). The model was trained on full articles, "
                           "so predictions on headlines or very short texts are less reliable.")
            if 0.35 <= res["p_fake"] <= 0.65:
                st.warning("The probabilities are close to 50/50: the model is uncertain about this text.")

        with right:
            ex_df = explain(res["text"])
            if len(ex_df):
                fig = go.Figure(go.Bar(x=ex_df.contribution, y=ex_df.term, orientation="h",
                                       marker_color=[RED if c > 0 else NAVY for c in ex_df.contribution]))
                fig.update_layout(title="Words that influenced this prediction<br><sup>red: towards FAKE  |  "
                                        "navy: towards REAL  (TF-IDF value x model weight)</sup>")
                st.plotly_chart(style_fig(fig, 420), width="stretch", config=PLOT_CFG)
            st.markdown(
                """<div class="card"><h4>What does this mean?</h4><p>The model compared the words and word pairs
                of this text with patterns it learned from about 30,000 labelled articles. The percentage says how
                strongly the text matches one class <b>according to the model</b>. It is <b>not</b> a verified
                probability that the article is factually true or false.</p></div>""",
                unsafe_allow_html=True,
            )
        st.markdown(f'<div class="notice">{DISCLAIMER}</div>', unsafe_allow_html=True)

    # --- Comparison of inputs -------------------------------------------------
    if ss.history:
        st.markdown("---")
        st.markdown("#### Comparison of the inputs tested in this session")
        hist = pd.DataFrame(ss.history)
        fig = go.Figure(go.Bar(
            x=[f"#{h['#']}" for h in ss.history], y=hist["P(FAKE)"],
            marker_color=[RED if p >= 0.5 else NAVY for p in hist["P(FAKE)"]],
            text=[f"{p:.0%}" for p in hist["P(FAKE)"]], textposition="outside",
            hovertext=hist["Input"], hoverinfo="text+y",
        ))
        fig.add_hline(y=0.5, line_dash="dash", line_color=GREY_TEXT)
        fig.update_layout(title="P(FAKE) for each tested input")
        fig.update_yaxes(range=[0, 1.12], tickformat=".0%")
        fig.update_xaxes(type="category")
        h1, h2 = st.columns([1, 1.4])
        with h1:
            st.plotly_chart(style_fig(fig, 300), width="stretch", config=PLOT_CFG)
        with h2:
            st.dataframe(hist, hide_index=True, width="stretch")
            if st.button("Clear comparison history", key="clear_history"):
                ss.history = []
                st.rerun()

# ===========================================================================
# C. HOW IT WORKS
# ===========================================================================
with tab_how:
    st.markdown("### The classification pipeline")
    st.markdown(
        """
<div class="pipe">
 <div class="step"><div class="n">INPUT</div><div class="t">News text</div><div class="s">headline or article</div></div>
 <div class="arrow">&rarr;</div>
 <div class="step"><div class="n">STEP 1</div><div class="t">Preprocessing</div><div class="s">clean and normalise the text</div></div>
 <div class="arrow">&rarr;</div>
 <div class="step"><div class="n">STEP 2</div><div class="t">TF-IDF</div><div class="s">text to numbers</div></div>
 <div class="arrow">&rarr;</div>
 <div class="step"><div class="n">STEP 3</div><div class="t">Logistic Regression</div><div class="s">weighted score to probability</div></div>
 <div class="arrow">&rarr;</div>
 <div class="step last"><div class="n">STEP 4</div><div class="t">Prediction</div><div class="s">REAL or FAKE + probabilities</div></div>
</div>
""",
        unsafe_allow_html=True,
    )
    tf = metrics["model"]["tfidf"] if metrics else {}
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """<div class="card"><h4>1. Text preprocessing</h4><p>Computers need consistent text. We
            <b>lowercase</b> everything and remove numbers, punctuation and links. Most importantly for this
            dataset, we remove <b>source signatures</b> such as the "WASHINGTON (Reuters) -" dateline, which
            appears in about 99% of the real articles. Otherwise the model would simply learn
            "Reuters = real".</p></div>""",
            unsafe_allow_html=True)
        st.markdown(
            f"""<div class="card"><h4>2. TF-IDF feature extraction</h4><p>Each article becomes a vector of
            {tf.get('vocabulary_size', 50000):,} numbers, one per word or word pair (for example
            "told reporters"). <b>TF</b> (term frequency) rewards words that are frequent in this article.
            <b>IDF</b> (inverse document frequency) lowers the weight of words that appear in almost every
            article. Common English stop words (the, and, of...) are removed.</p></div>""",
            unsafe_allow_html=True)
    with c2:
        st.markdown(
            """<div class="card"><h4>3. Logistic Regression</h4><p>The model learned one <b>weight per
            term</b>. It multiplies each TF-IDF value by its weight, adds everything up and passes the sum
            through the <b>sigmoid</b> function &sigma;(z) = 1 / (1 + e<sup>&minus;z</sup>). This gives a number
            between 0 and 1: the probability of the FAKE class. Positive weights push towards FAKE, negative
            weights towards REAL.</p></div>""",
            unsafe_allow_html=True)
        st.markdown(
            """<div class="card"><h4>4. Prediction output</h4><p>If P(FAKE) &ge; 0.5 the label is FAKE,
            otherwise REAL. Because the model is linear, we can show exactly <b>which words</b> pushed each
            decision. That makes it explainable, unlike many deep-learning models.</p></div>""",
            unsafe_allow_html=True)

    st.markdown("### The pipeline applied to the current text")
    current = ss.news_text.strip()
    if not current:
        st.info("Load an example or paste a text on the Live Detection tab, then come back here.")
    else:
        cleaned = clean_text(current)
        a, b = st.columns(2)
        with a:
            st.markdown("**Original text (first 600 characters)**")
            st.code(current[:600] + ("..." if len(current) > 600 else ""), language=None, wrap_lines=True)
        with b:
            st.markdown("**After preprocessing (step 1)**")
            st.code(cleaned[:600] + ("..." if len(cleaned) > 600 else ""), language=None, wrap_lines=True)
        vec = pipe[:-1].transform([current]).tocsr()
        names = pipe.named_steps["tfidf"].get_feature_names_out()
        order = np.argsort(vec.data)[::-1][:15]
        chips = "".join(f'<span class="chip">{html.escape(names[vec.indices[i]])} &middot; {vec.data[i]:.3f}</span>'
                        for i in order)
        st.markdown(f"**Step 2. Highest TF-IDF terms in this text** ({vec.nnz} non-zero features out of "
                    f"{len(names):,}):<br>{chips}", unsafe_allow_html=True)
        z = float(pipe.named_steps["clf"].decision_function(vec)[0])
        p = 1 / (1 + np.exp(-z))
        st.markdown(f"**Step 3. Logistic Regression score:** z = {z:+.3f}, so &sigma;(z) = **{p:.3f}** = P(FAKE)  \n"
                    f"**Step 4. Prediction:** {'FAKE' if p >= 0.5 else 'REAL'}")

    if metrics:
        st.markdown("### What the model learned overall")
        tt = metrics["top_terms"]
        both = pd.DataFrame(tt["real"][:12] + tt["fake"][:12]).sort_values("weight")
        fig = go.Figure(go.Bar(x=both.weight, y=both.term, orientation="h",
                               marker_color=[RED if w > 0 else NAVY for w in both.weight]))
        fig.update_layout(title="Strongest Logistic Regression weights (red: towards FAKE, navy: towards REAL)")
        st.plotly_chart(style_fig(fig, 560), width="stretch", config=PLOT_CFG)
        st.caption("Many strong terms describe writing style (e.g. 'said', weekday names, 'watch', 'video', "
                   "contractions such as 'didn'), not facts. This is why the model detects patterns, not truth.")

# ===========================================================================
# D. MODEL PERFORMANCE
# ===========================================================================
with tab_perf:
    if not metrics:
        st.error("results/evaluation_metrics.json not found. Train the model (notebook or train_model.py).")
    else:
        m = metrics["test_metrics"]
        sp = metrics["split"]
        st.markdown(f"### Results on the held-out test set ({sp['test_size_n']:,} articles never seen in training)")
        cards = [
            ("Accuracy", m["accuracy"], "share of all test articles classified correctly"),
            ("Precision (FAKE)", m["precision_fake"], "of the articles flagged FAKE, how many really were"),
            ("Recall (FAKE)", m["recall_fake"], "of the FAKE articles, how many were caught"),
            ("F1-score (FAKE)", m["f1_fake"], "harmonic mean of precision and recall"),
        ]
        for col, (lab, val, desc) in zip(st.columns(4), cards):
            col.markdown(f'<div class="metric"><div class="l">{lab}</div><div class="v">{val:.2%}</div>'
                         f'<div class="d">{desc}</div></div>', unsafe_allow_html=True)
        cv = metrics["cross_validation"]
        st.caption(f"5-fold cross-validation on the training set: accuracy {cv['accuracy_mean']:.2%} "
                   f"(std {cv['accuracy_std']:.2%}), F1 {cv['f1_mean']:.2%} (std {cv['f1_std']:.2%})  |  "
                   f"ROC-AUC on test: {m['roc_auc']:.4f}  |  trained {metrics['trained_at']}")

        c1, c2 = st.columns(2)
        with c1:
            cmx = metrics["confusion_matrix"]
            z = np.array(cmx["matrix"])
            txt = [[f"True Negative<br><b>{z[0,0]:,}</b><br>real kept as real",
                    f"False Positive<br><b>{z[0,1]:,}</b><br>real flagged as fake"],
                   [f"False Negative<br><b>{z[1,0]:,}</b><br>fake missed",
                    f"True Positive<br><b>{z[1,1]:,}</b><br>fake caught"]]
            fig = go.Figure(go.Heatmap(z=z, x=["Predicted REAL", "Predicted FAKE"], y=["Actual REAL", "Actual FAKE"],
                                       text=txt, texttemplate="%{text}", textfont=dict(size=14),
                                       colorscale=[[0, "#E6EAF0"], [1, NAVY]], showscale=False))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title="Confusion matrix")
            st.plotly_chart(style_fig(fig, 380), width="stretch", config=PLOT_CFG)
        with c2:
            cc = metrics["dataset"]["class_counts"]
            tot = sum(cc.values())
            fig = go.Figure(go.Bar(x=list(cc.keys()), y=list(cc.values()), marker_color=[NAVY, RED],
                                   text=[f"{v:,}" for v in cc.values()], textposition="outside"))
            fig.update_layout(title=f"Class distribution after cleaning ({tot:,} articles: "
                                    f"REAL {cc['REAL']/tot:.1%}, FAKE {cc['FAKE']/tot:.1%})")
            fig.update_yaxes(range=[0, max(cc.values()) * 1.15])
            st.plotly_chart(style_fig(fig, 380), width="stretch", config=PLOT_CFG)

        st.markdown("#### Classification report")
        rep = metrics["classification_report"]
        rows = [{"Class": k, "Precision": rep[k]["precision"], "Recall": rep[k]["recall"],
                 "F1-score": rep[k]["f1-score"], "Support": int(rep[k]["support"])}
                for k in ["REAL", "FAKE", "macro avg", "weighted avg"]]
        st.dataframe(pd.DataFrame(rows).style.format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1-score": "{:.4f}"}),
                     hide_index=True, width="stretch")

        st.markdown("#### What each metric means for fake news detection")
        cm_ = metrics["confusion_matrix"]
        st.markdown(f"""
- **Accuracy**: overall share of correct answers. It is meaningful here because the classes are fairly balanced, but it hides *which* mistakes are made.
- **Precision (FAKE)**: when the model says FAKE, how often is it right? Low precision means **real journalism is wrongly flagged** (false positives: **{cm_['fp']}** here), which harms trust and can look like censorship.
- **Recall (FAKE)**: of all fake articles, how many were caught? Low recall means **fake news slips through** (false negatives: **{cm_['fn']}** here).
- **F1-score**: one number that balances precision and recall. It drops if either one is poor.
- **Confusion matrix**: the four raw counts behind all the metrics above.
""")

        sa = metrics.get("shortcut_audit")
        if sa:
            st.markdown("#### Shortcut audit: why we removed \"Reuters\"")
            a1, a2 = st.columns(2)
            a1.markdown(f'<div class="metric red"><div class="l">Accuracy without removing source signatures</div>'
                        f'<div class="v">{sa["accuracy_without_shortcut_removal"]:.2%}</div>'
                        f'<div class="d">top REAL terms: {", ".join(sa["top_real_terms_without_shortcut_removal"][:5])}</div></div>',
                        unsafe_allow_html=True)
            a2.markdown(f'<div class="metric"><div class="l">Accuracy of the deployed model (signatures removed)</div>'
                        f'<div class="v">{m["accuracy"]:.2%}</div><div class="d">slightly lower, but it learns from the '
                        f'writing instead of a source tag</div></div>', unsafe_allow_html=True)
            st.caption("Same split and settings in both runs. A higher score is not always a better model: "
                       "the first one partly relies on a label leak.")

        with st.expander("Dataset cleaning steps (actual counts)"):
            steps = metrics["dataset"]["cleaning_steps"]
            st.dataframe(pd.DataFrame({"Step": list(steps.keys()), "Articles": list(steps.values())}),
                         hide_index=True, width="stretch")
            for n in metrics["dataset"]["leakage_notes"]:
                st.markdown(f"- {n}")

# ===========================================================================
# E. ABOUT
# ===========================================================================
with tab_about:
    st.markdown(f'<div class="notice">{DISCLAIMER}</div>', unsafe_allow_html=True)
    n_total = sum(metrics["dataset"]["class_counts"].values()) if metrics else None
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """<div class="card"><h4>Purpose</h4><p>Misinformation spreads faster than humans can check it.
            Automatic classifiers can help <b>prioritise</b> suspicious content for fact-checkers. This project
            shows how a lightweight, explainable NLP model learns to separate two kinds of news writing.</p></div>""",
            unsafe_allow_html=True)
        st.markdown(
            f"""<div class="card"><h4>Dataset: ISOT Fake News Dataset</h4><p>Created at the University of
            Victoria (ISOT lab). <b>True.csv</b>: 21,417 articles from Reuters (2016&ndash;2017).
            <b>Fake.csv</b>: 23,481 articles from websites flagged as unreliable by PolitiFact and Wikipedia.
            After removing short texts and duplicates, we kept <b>{f"{n_total:,}" if n_total else "-"}</b>
            articles. The topics are mainly US politics and world news.</p></div>""",
            unsafe_allow_html=True)
        st.markdown(
            """<div class="card"><h4>Algorithms</h4><p><b>TF-IDF</b> turns text into weighted word
            counts. <b>Logistic Regression</b> learns one weight per term and outputs a probability. Both run in
            seconds on a normal laptop without a GPU, and every result can be explained.</p></div>""",
            unsafe_allow_html=True)
    with c2:
        st.markdown(
            """<div class="card"><h4>Limitations</h4><ul>
            <li><b>It detects style, not truth.</b> It never checks a claim against reality (see Example 3).</li>
            <li><b>Dataset bias:</b> "real" means one agency's style (Reuters) and "fake" means a set of partisan
            sites. The model partly learns "Reuters style vs. blog style".</li>
            <li><b>Time and topic:</b> it was trained on 2016&ndash;2017 US politics, so new topics, names and events are unknown words.</li>
            <li><b>Language:</b> English only.</li>
            <li><b>Easy to fool:</b> a false story written in neutral agency style can be classified REAL, and an
            emotional but true story can be classified FAKE.</li>
            <li><b>High test scores</b> mean the model separates <i>these two sources</i> well, not that it would be
            98% accurate on any news found online.</li></ul></div>""",
            unsafe_allow_html=True)
        st.markdown(
            """<div class="card"><h4>Why human fact-checking remains important</h4><p>Fact-checkers trace
            sources, contact witnesses, and check data and context, which a word-pattern model cannot do. The
            responsible use of a tool like this is as a <b>first filter</b> that flags content for human review,
            never as an automatic judge of truth.</p></div>""",
            unsafe_allow_html=True)

st.markdown(f'<div class="footer">AI Fake News Detector &nbsp;|&nbsp; University presentation project &nbsp;|&nbsp; '
            f'TF-IDF + Logistic Regression &nbsp;|&nbsp; {html.escape(DISCLAIMER)}</div>', unsafe_allow_html=True)

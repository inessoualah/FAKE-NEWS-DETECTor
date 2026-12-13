# Presentation Guide — *Artificial Intelligence for Fake News Detection*

Every number in this guide comes from the actual training run (`results/evaluation_metrics.json`). If you retrain, check the Model Performance tab and update any figure that changed.

---

## 1. Short technical explanation (≈1 minute)

> "Our application is a supervised text classifier. We trained it on the ISOT Fake News Dataset from the University of Victoria. That dataset contains about 21,000 real articles from Reuters and 23,000 fake articles from sites flagged as unreliable by PolitiFact. After removing duplicates and very short texts, we kept 38,227 articles.
>
> Each article goes through a scikit-learn pipeline in three steps. First, preprocessing: we lowercase the text, remove links and punctuation, and remove the Reuters signature, because otherwise the model would cheat. Second, a TF-IDF vectorizer turns the text into 50,000 numerical features: words and pairs of words. Third, a Logistic Regression classifier combines those features into a probability that the text belongs to the FAKE class.
>
> We split the data 80/20 with stratification and fitted the vectorizer on the training data only. On 7,646 test articles the model had never seen, it reached 98.29% accuracy and an F1-score of 98.10% for the FAKE class. The model is saved with joblib, and the Streamlit app loads it to predict instantly."

---

## 2. TF-IDF and Logistic Regression, simply

### TF-IDF — turning text into numbers
A model can't read words, only numbers. TF-IDF gives each word (or word pair) in an article a score:

- **TF (Term Frequency):** how often the word appears in *this* article. Frequent here = probably important here.
- **IDF (Inverse Document Frequency):** `log(N / number of articles containing the word)`. A word found in almost every article ("said", "people") gets a **low** weight. A rarer, more distinctive word gets a **high** weight.
- **TF-IDF = TF × IDF.** A word scores high when it is frequent in this article but rare overall.

Our settings: unigrams + bigrams (`"told reporters"`, `"watch video"`), English stop words removed, 50,000 most useful terms, `sublinear_tf` (1 + log tf) so a word repeated 30 times doesn't dominate. Every article becomes a **sparse vector** of 50,000 numbers, most of them 0.

### Logistic Regression — turning numbers into a decision
- It learns **one weight per term** (w₁ … w₅₀₀₀₀) plus a bias b.
- For an article: **z = b + Σ wᵢ · tfidfᵢ**
- The **sigmoid** squashes z into a probability: **P(FAKE) = 1 / (1 + e⁻ᶻ)**
- If P(FAKE) ≥ 0.5 → FAKE, otherwise REAL.
- Training finds the weights that minimise **log-loss** (cross-entropy), with L2 regularisation (`C=1.0`) to avoid overfitting.
- **Positive weight → pushes towards FAKE; negative → towards REAL.** That makes the model *explainable*: the app shows which words pushed each decision.

**Why this combination?** It's fast (training takes ~30 s on a laptop CPU), needs no GPU, is a classic strong baseline for text classification, and every decision can be explained.

---

## 3. Live demonstration script (3–5 minutes)

**Colour code used everywhere in the app:** navy = REAL, red = FAKE.

**Before you start:** the app is already open (`streamlit run app.py`), browser zoomed to 110–125% so the back of the room can read it, on the Live Detection tab.

| Time | Who | Action | What to say |
|---|---|---|---|
| 0:00 | A | Show header | "This is our AI Fake News Detector. It's a real trained model, not a mock-up: every result you'll see is computed live." |
| 0:20 | A | Click **Example 1 — Wire-style report**, then **Detect News** | "Here's a neutral, news-agency style text we wrote about a fictional province. The model says **REAL, 99.5%**, shown as a navy panel. On the right you can see why: words like *said*, *told reporters*, *spokeswoman* and weekday names push it towards REAL." |
| 1:00 | B | Click **Example 2 — Sensational post**, then **Detect News** | "Now a typical viral post: capital letters, 'watch the video', 'they don't want you to know'. The panel turns red: **FAKE, ~100%**. The strongest words are *video*, *watch*, *just*, *breaking*: exactly the clickbait vocabulary of the fake articles in the dataset." |
| 1:40 | B | Click **Random test article — Fake.csv**, then **Detect News** (then True.csv if time allows) | "This is a real article from our 20% test set that the model never saw during training. Under the result you can see the dataset's label and whether the model got it right." |
| 2:20 | A | Click **Example 3 — The trap**, then **Detect News** | "Now the most important example. This text claims a water additive improves memory by 40%. We invented that claim, and it's completely unverified. But it's written in the calm style of a news agency… and the model says **REAL, 99.4%**." *(pause)* "This proves the model doesn't check facts. It recognises **writing style**." |
| 3:00 | A | Scroll to **Comparison** chart | "Here are all our inputs side by side. Same topic, water. Very different answers, depending only on how the text is written." |
| 3:20 | B | Open **Model Performance** | "On 7,646 unseen articles: 98.29% accuracy, 98.71% precision and 97.49% recall for fake news. The confusion matrix shows 44 real articles wrongly flagged and 87 fake articles missed." |
| 3:50 | B | Point to **Shortcut audit** | "One finding we're proud of: 99% of the real articles contained the word 'Reuters'. If we leave it in, accuracy goes *up* to 98.90%, but the model is just reading the source tag. We removed it on purpose. A higher score isn't always a better model." |
| 4:20 | A | Open **About**, show the disclaimer | "So: a useful first filter that can help fact-checkers prioritise, but never a judge of truth. *AI predictions are not proof of truth. Always verify important claims using reliable sources.*" |

**Backup plan:** if the laptop or projector fails, show `results/confusion_matrix.png` and `results/class_distribution.png` together with the screenshots in your slides.

---

## 4. Three example inputs (already built into the app)

All three are **original texts written for this project** about a fictional province ("Port Halden"). They are not real news. These are the predictions the model actually produced:

| # | Button | Style | Model output |
|---|---|---|---|
| 1 | Example 1 — Wire-style report | Neutral, attributed, named spokesperson | **REAL**: P(REAL) = 99.5% |
| 2 | Example 2 — Sensational post | Clickbait, emotional, "watch the video" | **FAKE**: P(FAKE) ≈ 100% |
| 3 | Example 3 — The trap | **Invented** claim written in neutral wire style | **REAL**: P(REAL) = 99.4% ← the model is fooled |

You can also use the two **Random test article** buttons. They pick a random real article from the held-out test split and show its dataset label next to the prediction. Since they're random, try a few before the talk.

---

## 5. False positives and false negatives

With FAKE as the positive class (test set):

| | Count | Meaning | Real-world cost |
|---|---|---|---|
| **False Positive (FP)** | **44** | A real article flagged as FAKE | Real journalism gets discredited or hidden. That damages trust and media freedom, and can look like censorship. |
| **False Negative (FN)** | **87** | A fake article classified REAL | Misinformation gets through, carrying an implicit "AI says it's real" stamp. |

Discussion points:
- Our model makes **about twice as many FN as FP**: it is a little "conservative" (precision 98.71% > recall 97.49%).
- **Which error is worse?** It depends on the use. For a *moderation* system that removes content automatically, FPs are dangerous (censorship), so you want high precision. For a *triage* tool that sends suspicious items to human fact-checkers, missing fakes is worse, so you want high recall.
- **The threshold (0.5) is a design choice.** Lowering it (e.g. 0.3) catches more fakes (recall ↑) but flags more real news (precision ↓). That's the precision–recall trade-off. ROC-AUC = 0.9978 means the ranking is very good at every threshold.
- **The most dangerous error in practice is Example 3:** a false claim written professionally. Real disinformation campaigns imitate professional style for exactly this reason.

---

## 6. Likely professor questions — and suggested answers

**Q1. 98% looks too good. Is it overfitting or leakage?**
> We checked three things. (1) The TF-IDF vectorizer is inside the Pipeline, so it's fitted on training data only. (2) We removed duplicates before splitting, so no article is in both sets. (3) 5-fold cross-validation on the training set gives 98.19% ± 0.13%, consistent with the 98.29% test score, so it isn't a lucky split. But we found a real leak: the Reuters signature, plus the `subject` column, which perfectly separates the classes. We removed both. The honest conclusion is that the score is high because the two *sources* write very differently. It doesn't mean the model would be 98% accurate on any news online.

**Q1b. How did you verify there is no leakage in the cleaning itself?**
> In the notebook (steps 6 and 8) we check four things. Texts with both labels are removed *before* deduplication: there were 0 in this dataset. No identical cleaned article appears in both train and test (assert). The vectorizer is only fitted inside the pipeline on training data. The test set is used once, in step 11. We also report one remaining weakness: 32 of the 7,646 test articles (0.42%) share a title with a training article but have different body text, so they are near-duplicates.

**Q2. Why Logistic Regression and not BERT / deep learning?**
> The project's goal was something lightweight, explainable and runnable on a laptop. LR trains in ~30 seconds on a CPU, predicts instantly, and each word's influence can be shown directly. On this dataset a transformer might gain a fraction of a percent, but it would also pick up the same source-style bias, at a much higher cost. A transformer would make sense for a harder, more diverse dataset.

**Q3. What does the probability mean?**
> It's the model's estimated probability that the text belongs to the FAKE class, *given the patterns in its training data*. It is **not** the probability that the claim is true. Logistic Regression probabilities are usually reasonably calibrated in-distribution, but on texts unlike the training data (new topics, other languages, short headlines) they can be overconfident. Example 3 got 99.4% REAL and is false.

**Q4. What did the model actually learn?**
> Mostly style. The strongest REAL words are *said*, weekday names, *spokesman*, *told reporters*: typical Reuters attribution. The strongest FAKE words are *video*, *watch*, *just*, *read*, *breaking* and contractions like *didn't*. Some political names (e.g. *obama*, *hillary*) also carry weight, which reflects topic bias in 2016–2017 articles. You can see all of this in the "How it works" tab.

**Q5. How does it do on headlines only?**
> We tested it: on the 7,646 test headlines alone, accuracy drops to **83.25%**, versus 98.29% with the full article. That's why the app warns when the input is shorter than 40 words.

**Q6. Why remove stop words? Doesn't style live in function words?**
> Good point. Function words do carry style, and removing them may lose some signal. We kept the standard English list for simplicity and interpretability. A possible experiment would be to compare with stop words kept and with character n-grams.

**Q7. How would you improve the system?**
> (1) Test on a different dataset (e.g. LIAR, FakeNewsNet) to measure generalisation. (2) Use more diverse sources so "real" isn't one agency's style. (3) Add claim-level fact verification: retrieve evidence from trusted sources and compare it with the claim (retrieval + natural language inference). (4) Use metadata such as source reputation and propagation patterns. (5) Retrain regularly, because news topics and vocabulary change.

**Q8. How did you handle class imbalance?**
> After cleaning: 54.7% REAL / 45.3% FAKE, a mild imbalance. We used a stratified split so both sets keep this ratio, and we report per-class precision/recall/F1 and macro averages, not just accuracy. No resampling was needed.

**Q9. Why did so many rows disappear during cleaning?**
> Fake.csv contains over 6,000 duplicate texts (the same stories republished) and 630 rows with an empty body. Keeping duplicates would inflate the test score, because the model would be tested on articles it already memorised. We went from 44,898 rows to 38,227 unique articles.

**Q10. Could someone fool your model on purpose?**
> Yes, easily, and we show it live with Example 3. Rewriting a false story in neutral agency style flips the prediction. This is an adversarial weakness of style-based detection.

**Q11. Where can we see the whole training process?**
> In `notebooks/fake_news_detection.ipynb`. It runs top to bottom in about 3 minutes, from loading the CSVs to saving the pipeline the app uses. `train_model.py` is the same workflow as a single command and produces an identical model (we checked: same metrics, same vocabulary, same coefficients).

---

## 7. Why the model cannot verify the truth of an article

1. **It has no access to the world.** It sees only the words of the text, not databases, sources or evidence. Truth is a relation between a claim and reality, and the model never sees reality.
2. **It learned correlations, not facts.** Its knowledge is that, in the training set, certain words appeared more often in one class. "Said on Tuesday" correlates with Reuters, not with truth.
3. **Its labels come from the source, not from checking each claim.** In ISOT, "real" means "published by Reuters" and "fake" means "published by a flagged site". The model learns to recognise sources and styles.
4. **It's frozen in time.** It was trained on 2016–2017 articles. New events, people and topics are unknown words.
5. **Style can be faked.** A lie written professionally looks REAL. A true story written emotionally looks FAKE.

**Conclusion line for the slides:**
> *"AI can help us find suspicious content faster, but deciding what is true still requires evidence, sources, and human judgement."*

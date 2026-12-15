# Model Card — SpamShield 1.0.0

## Intended use

Classify short English SMS messages as **ham** (legitimate) or **spam** (unsolicited / malicious). Intended for research, demos and as a baseline for a moderation pipeline. **Not** a substitute for a production anti-abuse system, and not intended for email threads, legal decisions or profiling people.

## Data

- **Source:** UCI SMS Spam Collection (public PyCon 2016 tutorial mirror).
- **Size:** 5,572 labeled messages → 5,158 after trimming and deduplication (4,516 ham / 642 spam; 87.5% ham).
- **Split:** stratified 80/20 (4,126 train / 1,032 test), `random_state=42`.
- **No external text is used at training or inference** beyond this bundled dataset.

## Preprocessing and features

1. Lowercase; replace URLs, emails, phone numbers, money amounts and standalone numbers with sentinel tokens so their presence remains learnable.
2. Word TF-IDF (1–2 grams, sublinear TF, `min_df=2`, capped at 20k features).
3. Character TF-IDF (`char_wb`, 3–5 grams, capped at 30k features) to resist obfuscation/spelling tricks.
4. 16 scaled numeric signals: length, word count, digit/uppercase ratios, punctuation counts, and counts of links, emails, phones, amounts, shortcodes, urgency/reward/action words.

## Training procedure

Three estimators are compared by 5-fold stratified CV on the training split only: Logistic Regression (`alpha=0.25` / `C=4` on older sklearn), Multinomial NB (`alpha=0.3`) and Complement NB (`alpha=0.3`). The best CV F1 wins. Its decision threshold is tuned to maximize F1 on out-of-fold predictions (restricted to 0.15–0.85) and only then evaluated once on the held-out test set.

## Performance

| Metric | Value |
| --- | ---: |
| Accuracy | 0.9913 |
| Precision (spam) | 0.9917 |
| Recall (spam) | 0.9375 |
| F1 (spam) | 0.9639 |
| ROC-AUC | 0.9939 |
| PR-AUC | 0.9787 |

Confusion matrix (rows = actual ham/spam, columns = predicted ham/spam): `[[903, 1], [8, 120]]`. Full details in [`artifacts/metrics.json`](artifacts/metrics.json) after training.

## Explainability

At inference the API exposes the highest-magnitude `coefficient × feature-value` contributions (or log-likelihood ratio contributions for Naive Bayes). These are **feature attributions, not causal explanations**. Character n-grams can look fragmented (e.g. `fre`, `win`).

## Limitations and risks

- English-only; performance on other languages, emojis-heavy messages or very long text is unmeasured.
- Dataset dates from 2012–2013; modern phishing/smishing patterns (link shorteners, brand impersonation) may be missed.
- A low false-positive rate is prioritized, but 1 in 904 legitimate messages was still flagged in the test set.
- Scores are not guaranteed calibrated probabilities; treat them as ranking signals. Adversarial input can evade any classical text classifier.
- Do not use this model to make consequential decisions about individuals without human review.

## Maintenance

Retrain with `python -m spamshield.cli train`. CI blocks a merge if held-out F1 < 0.90 or ROC-AUC < 0.95.

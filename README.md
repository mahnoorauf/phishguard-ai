# 🛡️ PhishGuard AI

**An AI-based phishing and social-engineering detector for emails and URLs, built to measure what it actually learned and not just report a high score.**

PhishGuard classifies an email or message as phishing or legitimate, explains *why* (which words pushed the decision and which social-engineering tactics it spotted), and checks suspicious links with a separate URL model. It all runs in an interactive Streamlit app.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20baselines-F7931E?logo=scikitlearn&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-DistilBERT-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

---

## ✨ Features

| Tab | What it does |
|---|---|
| **📧 Email Analyzer** | Paste an email and get a phishing probability, a risk gauge, per-word contributions, and highlighted social-engineering phrases (urgency, authority, fear, call-to-action). You can optionally switch to the fine-tuned DistilBERT model. |
| **🔗 URL Analyzer** | Scores a link with a Random Forest trained on URL structure features (length, subdomains, IPs, suspicious keywords, and so on). Falls back to rule-based checks if no model is present. |
| **📊 Model Performance** | Side-by-side metrics, confusion matrices, DistilBERT training history, and the top global phishing indicators. |

## 📈 Results

Evaluated on a held-out, stratified 20% test split (3,484 emails) after de-duplication:

| Model (TF-IDF features) | F1 | ROC-AUC | Precision | Recall | 5-fold CV F1 |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.838** | **0.947** | 0.800 | 0.880 | 0.836 ± 0.006 |
| Linear SVM (calibrated) | 0.825 | 0.946 | 0.851 | 0.801 | 0.826 ± 0.009 |
| Random Forest | 0.797 | 0.924 | 0.726 | 0.884 | 0.806 ± 0.007 |

The train/test F1 gap is under 1.5% for every model, so they aren't overfitting.

## 🔍 The interesting part: making the model honest

The first models scored **suspiciously high**. Digging in showed they weren't learning phishing at all:

1. **Data leakage.** About **4.63% of emails appeared in both the train and test sets.** Duplicates are now removed *before* splitting (`src/preprocess.py`).
2. **Shortcut learning.** The "legitimate" class was almost entirely the Enron corpus, and much of the "phishing" class was pharmaceutical or advance-fee spam. The models learned to recognise the *source* of an email (words like `enron`, `houston`, `viagra`) instead of phishing behaviour.

Those corpus-identity words are now blocked (`src/train_baselines.py`), which forces the models to rely on real phishing signals: urgency, credential requests, impersonation and calls to action. Scores dropped to a realistic **~84% F1**, but now they reflect what the model would do on emails it has never seen.

> A lower score you can trust beats a perfect one that measures the wrong thing.

## 🧠 How it works

```
email text ──► clean (strip HTML, URLs → URLTOKEN, emails → EMAILTOKEN)
           ──► de-duplicate ──► stratified 80/20 split
           ──► TF-IDF (1–2 grams, artifact stop-words) ──► LR / SVM / RF
           └─► DistilBERT fine-tuning (optional, GPU)
           + 11 hand-crafted social-engineering features (urgency, fear, caps ratio, …)
```

## 🗂️ Project structure

```
phishguard-ai/
├── app.py                  # Streamlit app (3 tabs)
├── train.py                # Training entry point
├── requirements.txt        # App dependencies
├── requirements-distilbert.txt
├── src/
│   ├── preprocess.py       # Cleaning, de-duplication, social-engineering features
│   ├── train_baselines.py  # TF-IDF + LR / SVM / RF with artifact filtering
│   ├── train_distilbert.py # DistilBERT fine-tuning (PyTorch + 🤗 Transformers)
│   ├── url_classifier.py   # URL feature extraction + Random Forest
│   └── explainability.py   # Word contributions & global feature importance
└── models/                 # Trained baseline + URL models and metrics (JSON)
```

## 🚀 Run it locally

```bash
git clone https://github.com/mahnoorauf/phishguard-ai.git
cd phishguard-ai
pip install -r requirements.txt
streamlit run app.py
```

The trained baseline and URL models are already in `models/`, so the app works straight away.

### Retrain

Put the email dataset (a CSV with an email-text column and a label column) in `data/raw/`, then:

```bash
# TF-IDF baselines only (CPU, ~1 min)
python train.py --emails data/raw/Phishing_Email.csv --skip-distilbert

# Also fine-tune DistilBERT (GPU recommended)
pip install -r requirements-distilbert.txt
python train.py --emails data/raw/Phishing_Email.csv --distilbert-subset 5000

# Add the URL model
python train.py --emails data/raw/Phishing_Email.csv --urls data/raw/phishing_urls.csv --skip-distilbert
```

## 🛠️ Tech stack

Python · scikit-learn · PyTorch · Hugging Face Transformers (DistilBERT) · pandas · NumPy · Streamlit · Plotly

---

Built by **[Mahnoor Rauf](https://mahnoor-rauf.vercel.app)** as an AI course project at FAST-NUCES Lahore.

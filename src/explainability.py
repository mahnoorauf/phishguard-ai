import os
import json
import numpy as np
from src.preprocess import URGENCY_WORDS, AUTHORITY_WORDS, FEAR_WORDS, ACTION_WORDS


def get_word_contributions(pipeline, text: str) -> list:
    """
    Compute word-level phishing contributions for a TF-IDF + LR pipeline.
    Equivalent to SHAP for linear models: contribution = tfidf_weight * lr_coefficient.
    Returns list of (word, score) sorted by |score| descending.
    """
    tfidf = pipeline.named_steps['tfidf']
    clf   = pipeline.named_steps['clf']

    if not hasattr(clf, 'coef_'):
        return []

    X            = tfidf.transform([text])
    feature_names = tfidf.get_feature_names_out()
    coef          = clf.coef_

    if coef.shape[0] == 1:
        coef_phishing = coef[0]
    else:
        coef_phishing = coef[1] if coef.shape[0] > 1 else coef[0]

    x_dense       = X.toarray()[0]
    contributions = x_dense * coef_phishing

    nonzero_idx = np.nonzero(x_dense)[0]
    result = [
        (str(feature_names[i]), float(contributions[i]))
        for i in nonzero_idx
    ]
    result.sort(key=lambda x: abs(x[1]), reverse=True)
    return result[:25]


def highlight_suspicious_phrases(text: str) -> list:
    """Return detected social engineering phrases with category and color."""
    text_lower = text.lower()
    findings   = []

    categories = [
        ('Urgency',        URGENCY_WORDS,   '#ff9900'),
        ('Authority',      AUTHORITY_WORDS, '#9b59b6'),
        ('Fear',           FEAR_WORDS,      '#e74c3c'),
        ('Action Request', ACTION_WORDS,    '#e67e22'),
    ]

    seen = set()
    for category, words, color in categories:
        for word in words:
            if word in text_lower and word not in seen:
                seen.add(word)
                findings.append({
                    'phrase':   word,
                    'category': category,
                    'color':    color,
                })

    return findings


def compute_shap_for_training(
    pipeline,
    X_sample,
    models_dir: str = 'models',
    n_samples: int  = 500,
) -> dict:
    """
    Compute global feature importance for a TF-IDF + LR pipeline.
    Uses LR coefficients directly (equivalent to SHAP for linear models,
    but works without the shap package and never fails silently).
    """
    tfidf = pipeline.named_steps['tfidf']
    clf   = pipeline.named_steps['clf']

    if not hasattr(clf, 'coef_'):
        print("  Feature importance: model has no coef_ — skipping (only works with LR).")
        return {}

    feature_names = tfidf.get_feature_names_out()
    coef          = clf.coef_[0]           # shape (n_features,)
    importance    = np.abs(coef)           # magnitude = feature importance

    top_idx      = np.argsort(importance)[-30:][::-1]
    top_features = {
        str(feature_names[i]): round(float(importance[i]), 6)
        for i in top_idx
    }

    out_path = os.path.join(models_dir, 'shap_top_features.json')
    with open(out_path, 'w') as f:
        json.dump(top_features, f, indent=2)

    print(f"  Feature importance saved to '{out_path}'")
    print("  Top indicators: " + ", ".join(list(top_features.keys())[:8]))
    return top_features

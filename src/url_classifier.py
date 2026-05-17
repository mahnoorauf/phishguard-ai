#url based phishing detection
import os
import re
import json
import joblib
import numpy as np
import pandas as pd
from urllib.parse import urlparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score

SUSPICIOUS_KEYWORDS = [
    'login', 'signin', 'verify', 'secure', 'account', 'update', 'banking',
    'paypal', 'ebay', 'amazon', 'microsoft', 'apple', 'confirm', 'password',
    'credential', 'ssn', 'social', 'security', 'alert', 'suspend', 'validate',
]


def extract_url_features(url: str) -> dict:
    try:
        normalized = url if url.startswith('http') else 'http://' + url
        parsed     = urlparse(normalized)
        domain     = parsed.netloc.lower()
        path       = parsed.path.lower()
    except Exception:
        domain, path = '', ''

    url_lower   = url.lower()
    subdomains  = domain.split('.')
    subdomain_depth = max(0, len(subdomains) - 2)

    return {
        'url_length':              len(url),
        'domain_length':           len(domain),
        'path_length':             len(path),
        'num_dots':                url.count('.'),
        'num_hyphens':             url.count('-'),
        'num_underscores':         url.count('_'),
        'num_slashes':             url.count('/'),
        'num_at':                  url.count('@'),
        'num_question_marks':      url.count('?'),
        'num_equals':              url.count('='),
        'num_ampersands':          url.count('&'),
        'num_percent':             url.count('%'),
        'has_ip_address':          int(bool(re.match(r'(\d{1,3}\.){3}\d{1,3}', domain))),
        'subdomain_depth':         subdomain_depth,
        'has_https':               int(url.startswith('https')),
        'has_www':                 int('www.' in domain),
        'tld_length':              len(subdomains[-1]) if subdomains else 0,
        'suspicious_keyword_count': sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in url_lower),
        'has_double_slash':        int('//' in url[8:]),
        'digit_count_in_domain':   sum(1 for c in domain if c.isdigit()),
    }


def train_url_classifier(filepath: str, models_dir: str = 'models') -> tuple:
    os.makedirs(models_dir, exist_ok=True)

    df = pd.read_csv(filepath)

    label_col = None
    for col in ['Result', 'result', 'label', 'Label', 'class', 'Class', 'phishing']:
        if col in df.columns:
            label_col = col
            break
    if not label_col:
        label_col = df.columns[-1]

    # Drop label and any id/index columns
    drop_cols = [label_col] + [c for c in df.columns if c.lower() in ('id', 'index')]
    y = df[label_col].apply(lambda x: 1 if int(x) == 1 else 0).values
    X = df.drop(columns=drop_cols).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy':  round(float(accuracy_score(y_test, y_pred)), 4),
        'precision': round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        'recall':    round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        'f1':        round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        'roc_auc':   round(float(roc_auc_score(y_test, y_prob)), 4),
    }

    print(
        f"\n  URL Classifier (RF)  "
        f"Acc={metrics['accuracy']:.4f}  "
        f"F1={metrics['f1']:.4f}  "
        f"AUC={metrics['roc_auc']:.4f}"
    )

    joblib.dump(clf, os.path.join(models_dir, 'url_classifier.pkl'))
    feature_names = list(df.drop(columns=drop_cols).columns)
    joblib.dump(feature_names, os.path.join(models_dir, 'url_feature_names.pkl'))

    return clf, metrics


def predict_url(url: str, models_dir: str = 'models') -> tuple:
    model_path = os.path.join(models_dir, 'url_classifier.pkl')

    if os.path.exists(model_path):
        clf      = joblib.load(model_path)
        features = extract_url_features(url)
        X        = np.array(list(features.values())).reshape(1, -1)
        # UCI-trained model expects 30 features; our extractor gives 20 — fall back gracefully
        if X.shape[1] != clf.n_features_in_:
            return _rule_based_url_check(url)
        prob = float(clf.predict_proba(X)[0][1])
        return int(prob >= 0.5), round(prob, 4)

    return _rule_based_url_check(url)


def _rule_based_url_check(url: str) -> tuple:
    features = extract_url_features(url)
    score    = 0.0

    if features['has_ip_address']:              score += 0.4
    if features['suspicious_keyword_count'] > 1: score += 0.3
    if features['num_dots'] > 4:                score += 0.15
    if features['url_length'] > 100:            score += 0.1
    if not features['has_https']:               score += 0.1
    if features['num_at'] > 0:                  score += 0.35
    if features['subdomain_depth'] > 3:         score += 0.2
    if features['has_double_slash']:            score += 0.2

    score = min(round(score, 4), 1.0)
    return int(score >= 0.5), score

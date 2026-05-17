import re
import pandas as pd
import numpy as np
from typing import Optional

URGENCY_WORDS = [
    'urgent', 'immediately', 'asap', 'expire', 'expires', 'expiring',
    'limited time', 'act now', 'final notice', 'last chance', 'deadline',
    'suspended', 'verify now', 'confirm now', 'alert', '24 hours', '48 hours',
    'right away', 'without delay', 'do not ignore',
]
AUTHORITY_WORDS = [
    'paypal', 'amazon', 'microsoft', 'apple', 'google', 'facebook',
    'bank', 'chase', 'wells fargo', 'citibank', 'irs', 'fbi', 'government',
    'official', 'security team', 'support team', 'helpdesk', 'admin',
    'customer service', 'fraud department',
]
FEAR_WORDS = [
    'suspended', 'blocked', 'unauthorized', 'breach', 'compromised',
    'violation', 'illegal', 'lawsuit', 'penalty', 'warning', 'hacked',
    'stolen', 'locked', 'disabled', 'terminated', 'closed', 'detected',
    'suspicious activity', 'unusual activity',
]
ACTION_WORDS = [
    'click', 'click here', 'verify', 'confirm', 'update', 'login',
    'sign in', 'log in', 'enter', 'provide', 'submit', 'reset',
    'validate', 'open attachment', 'download', 'follow the link',
]


def clean_email_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http[s]?://\S+|www\.\S+', ' URLTOKEN ', text)
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', ' EMAILTOKEN ', text)
    text = re.sub(r'[^\w\s.,!?$%#]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()


def extract_social_engineering_features(text: str) -> dict:
    if not isinstance(text, str):
        text = ""
    text_lower = text.lower()
    total_chars = max(len(text), 1)
    words = text.split()
    total_words = max(len(words), 1)

    return {
        'urgency_score':   sum(1 for w in URGENCY_WORDS   if w in text_lower),
        'authority_score': sum(1 for w in AUTHORITY_WORDS if w in text_lower),
        'fear_score':      sum(1 for w in FEAR_WORDS      if w in text_lower),
        'action_score':    sum(1 for w in ACTION_WORDS    if w in text_lower),
        'exclamation_count': text.count('!'),
        'caps_ratio':      round(sum(1 for c in text if c.isupper()) / total_chars, 4),
        'url_count':       len(re.findall(r'http[s]?://', text_lower)),
        'has_html':        int(bool(re.search(r'<[a-z][\s\S]*>', text, re.IGNORECASE))),
        'text_length':     len(text),
        'avg_word_length': round(sum(len(w) for w in words) / total_words, 2),
        'digit_ratio':     round(sum(1 for c in text if c.isdigit()) / total_chars, 4),
    }


def load_and_preprocess_email_dataset(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df.dropna(subset=df.columns.tolist(), inplace=True)
    df.reset_index(drop=True, inplace=True)

    text_col = _detect_column(df, ['text', 'email', 'body', 'message', 'content'])
    label_col = _detect_column(df, ['type', 'label', 'class', 'spam', 'phishing', 'category'])

    if not text_col or not label_col:
        raise ValueError(
            f"Cannot auto-detect columns. Found: {list(df.columns)}\n"
            "Expected a column with text/email/body AND a column with type/label/class."
        )

    df = df.rename(columns={text_col: 'email_text', label_col: 'raw_label'})
    df['cleaned_text'] = df['email_text'].apply(clean_email_text)
    df['label'] = df['raw_label'].apply(
        lambda x: 1 if any(w in str(x).lower() for w in ['phish', 'spam']) else 0
    )

    se_features = df['email_text'].apply(extract_social_engineering_features)
    se_df = pd.DataFrame(list(se_features))
    df = pd.concat([df.reset_index(drop=True), se_df.reset_index(drop=True)], axis=1)

    df = df[df['cleaned_text'].str.len() > 20].reset_index(drop=True)

    # Remove duplicate emails before any split so the same email cannot
    # appear in both train and test (confirmed 4.63% cross-split contamination).
    n_before = len(df)
    df = df.drop_duplicates(subset=['cleaned_text']).reset_index(drop=True)
    n_removed = n_before - len(df)
    if n_removed:
        print(f"[Preprocess] Removed {n_removed} duplicate emails.")

    phishing_count = int(df['label'].sum())
    legit_count = int((df['label'] == 0).sum())
    print(f"[Preprocess] {len(df)} samples | Phishing: {phishing_count} | Legitimate: {legit_count}")
    return df


def _detect_column(df: pd.DataFrame, keywords: list) -> Optional[str]:
    for col in df.columns:
        if any(kw in col.lower() for kw in keywords):
            return col
    return None

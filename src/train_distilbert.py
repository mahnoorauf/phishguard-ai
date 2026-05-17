import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from tqdm import tqdm


class PhishingEmailDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length: int = 256):
        enc = tokenizer(
            list(texts),
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt',
        )
        self.input_ids      = enc['input_ids']
        self.attention_mask = enc['attention_mask']
        self.labels         = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'input_ids':      self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'labels':         self.labels[idx],
        }


def train_distilbert(
    df: pd.DataFrame,
    models_dir: str   = 'models',
    epochs: int       = 3,
    batch_size: int   = 16,
    max_length: int   = 256,
    subset_size: int  = None,
    learning_rate: float = 2e-5,
) -> tuple:
    os.makedirs(models_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*55}")
    print("  DISTILBERT FINE-TUNING")
    print(f"{'='*55}")
    print(f"  Device : {device}")

    if subset_size:
        df = df.sample(n=min(subset_size, len(df)), random_state=42).reset_index(drop=True)
        print(f"  Subset : {len(df)} samples (use --distilbert-subset to change)")

    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'].values,
        df['label'].values,
        test_size=0.2,
        random_state=42,
        stratify=df['label'].values,
    )
    print(f"  Train  : {len(X_train)}  |  Test: {len(X_test)}\n")

    tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
    model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased', num_labels=2
    ).to(device)

    train_ds = PhishingEmailDataset(X_train, y_train, tokenizer, max_length)
    test_ds  = PhishingEmailDataset(X_test,  y_test,  tokenizer, max_length)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    optimizer     = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps   = len(train_loader) * epochs
    scheduler     = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )

    history = []
    all_preds, all_probs, all_labels_eval = [], [], []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc=f'  Epoch {epoch+1}/{epochs}', ncols=80):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        model.eval()
        ep_preds, ep_probs, ep_labels = [], [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
                preds = (probs >= 0.5).long()
                ep_preds.extend(preds.cpu().numpy())
                ep_probs.extend(probs.cpu().numpy())
                ep_labels.extend(batch['labels'].cpu().numpy())

        acc = accuracy_score(ep_labels, ep_preds)
        f1  = f1_score(ep_labels, ep_preds, zero_division=0)
        auc = roc_auc_score(ep_labels, ep_probs)
        history.append({'epoch': epoch + 1, 'loss': round(avg_loss, 4),
                        'accuracy': round(acc, 4), 'f1': round(f1, 4), 'auc': round(auc, 4)})
        print(f"  Epoch {epoch+1} | Loss={avg_loss:.4f} | Acc={acc:.4f} | F1={f1:.4f} | AUC={auc:.4f}")

        all_preds, all_probs, all_labels_eval = ep_preds, ep_probs, ep_labels

    save_path = os.path.join(models_dir, 'distilbert_phishing')
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"\n  DistilBERT saved to '{save_path}'\n")

    final_metrics = {
        'DistilBERT': {
            'accuracy':         round(float(accuracy_score(all_labels_eval, all_preds)), 4),
            'precision':        round(float(precision_score(all_labels_eval, all_preds, zero_division=0)), 4),
            'recall':           round(float(recall_score(all_labels_eval, all_preds, zero_division=0)), 4),
            'f1':               round(float(f1_score(all_labels_eval, all_preds, zero_division=0)), 4),
            'roc_auc':          round(float(roc_auc_score(all_labels_eval, all_probs)), 4),
            'confusion_matrix': confusion_matrix(all_labels_eval, all_preds).tolist(),
            'training_history': history,
        }
    }

    baseline_path = os.path.join(models_dir, 'baseline_metrics.json')
    if os.path.exists(baseline_path):
        with open(baseline_path) as f:
            baseline_metrics = json.load(f)
        final_metrics = {**baseline_metrics, **final_metrics}

    with open(os.path.join(models_dir, 'all_metrics.json'), 'w') as f:
        json.dump(final_metrics, f, indent=2)

    return model, tokenizer, final_metrics

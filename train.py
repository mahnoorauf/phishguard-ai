"""
PhishGuard AI: training entry point.

Examples
--------
  # Baselines + URL model (fast, CPU-friendly)
  python train.py --emails data/raw/Phishing_Email.csv --urls data/raw/phishing_urls.csv --skip-distilbert

  # Also fine-tune DistilBERT (GPU recommended)
  python train.py --emails data/raw/Phishing_Email.csv --distilbert-subset 5000
"""
import argparse
import os

import joblib

from src.preprocess import load_and_preprocess_email_dataset
from src.train_baselines import train_and_evaluate
from src.explainability import compute_shap_for_training


def main():
    parser = argparse.ArgumentParser(description="Train PhishGuard AI models")
    parser.add_argument("--emails", default="data/raw/Phishing_Email.csv",
                        help="CSV with an email text column and a label column")
    parser.add_argument("--urls", default=None,
                        help="Optional CSV of URL features for the URL classifier")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--skip-distilbert", action="store_true",
                        help="Only train the TF-IDF baselines (no GPU needed)")
    parser.add_argument("--distilbert-subset", type=int, default=None,
                        help="Fine-tune DistilBERT on a random subset of N emails")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    # 1. Load, clean, and de-duplicate emails (prevents train/test leakage)
    df = load_and_preprocess_email_dataset(args.emails)

    # 2. TF-IDF baselines: Logistic Regression, Random Forest, Linear SVM
    train_and_evaluate(df, models_dir=args.models_dir)

    # 3. Global feature importance from the Logistic Regression pipeline
    lr_path = os.path.join(args.models_dir, "logistic_regression_pipeline.pkl")
    if os.path.exists(lr_path):
        compute_shap_for_training(joblib.load(lr_path), df["cleaned_text"], models_dir=args.models_dir)

    # 4. Optional: DistilBERT fine-tuning
    if not args.skip_distilbert:
        from src.train_distilbert import train_distilbert
        train_distilbert(df, models_dir=args.models_dir,
                         epochs=args.epochs, subset_size=args.distilbert_subset)

    # 5. Optional: URL classifier
    if args.urls:
        from src.url_classifier import train_url_classifier
        train_url_classifier(args.urls, models_dir=args.models_dir)

    print("\nDone. Launch the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()

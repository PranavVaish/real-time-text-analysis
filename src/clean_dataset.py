"""
src/clean_dataset.py
─────────────────────────────────────────────────────────────────────────────
Advanced Dataset Cleaning using Confident Learning (Cleanlab).

Strategy:
  1. Train a lightweight cross-validated TF-IDF + Logistic Regression to
     generate out-of-fold predicted probabilities for every training sample.
     (No GPU required — runs purely on CPU in minutes.)
  2. Feed those probabilities into Cleanlab's `find_label_issues` which uses
     the Confident Learning algorithm to identify mislabeled samples.
  3. Remove identified label errors.
  4. Re-balance the cleaned dataset with class-aware oversampling so that
     no class is more than 1.2x the size of the smallest class.
  5. Save to data/final_dataset_v4/train_superclean.parquet

Output:
  data/final_dataset_v4/train_superclean.parquet
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from cleanlab.filter import find_label_issues

TRAIN_PATH   = "data/final_dataset_v4/train.parquet"
OUTPUT_PATH  = "data/final_dataset_v4/train_superclean.parquet"
RANDOM_SEED  = 42
N_SPLITS     = 5       # 5-fold cross-validation
TARGET_RATIO = 1.15    # Max class imbalance ratio after oversampling


def main():
    print("=" * 60)
    print("  Confident Learning — Advanced Dataset Cleaning")
    print("=" * 60)

    # ── Step 1: Load ──────────────────────────────────────────────
    print("\n[1/5] Loading training data...")
    df = pq.read_table(TRAIN_PATH).to_pandas()
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df["label"] = df["label"].astype(int)
    df = df.reset_index(drop=True)

    print(f"      Loaded {len(df):,} samples")
    print("      Class distribution:")
    vc = df["label"].value_counts().sort_index()
    for lbl, cnt in vc.items():
        print(f"        Class {lbl}: {cnt:,} ({100*cnt/len(df):.1f}%)")

    # ── Step 2: Cross-validated probability estimation ─────────────
    print(f"\n[2/5] Training TF-IDF + Logistic Regression ({N_SPLITS}-fold CV)...")
    print("      (This runs on CPU — should take 2–5 minutes)")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=100_000,
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="saga",    # saga supports n_jobs + multinomial natively
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )),
    ])

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

    X = df["text"].to_numpy(dtype=str)
    y = df["label"].to_numpy(dtype=int)

    pred_probs = cross_val_predict(
        pipeline,
        X,
        y,
        cv=skf,
        method="predict_proba",
        n_jobs=1,   # Must be 1 when pipeline itself uses n_jobs=-1
        verbose=3,
    )

    print(f"      Predicted probability matrix shape: {pred_probs.shape}")

    # ── Step 3: Confident Learning — Find Label Issues ─────────────
    print("\n[3/5] Running Confident Learning to find label issues...")

    label_issues_idx = find_label_issues(
        labels=df["label"].values,
        pred_probs=pred_probs,
        return_indices_ranked_by="self_confidence",  # Remove worst offenders first
        filter_by="prune_by_noise_rate",             # Most reliable filter
        verbose=True,
    )

    n_issues = len(label_issues_idx)
    pct_issues = 100 * n_issues / len(df)
    print(f"      Found {n_issues:,} label issues ({pct_issues:.1f}% of dataset)")

    # Show breakdown of which classes are most affected
    issue_labels = df.iloc[label_issues_idx]["label"].value_counts().sort_index()
    print("      Issues by class:")
    for lbl, cnt in issue_labels.items():
        name = {0: "negative", 1: "neutral", 2: "positive"}[lbl]
        print(f"        Class {lbl} ({name}): {cnt:,} issues")

    # ── Step 4: Remove noisy samples ──────────────────────────────
    print("\n[4/5] Removing noisy samples...")
    clean_mask = np.ones(len(df), dtype=bool)
    clean_mask[label_issues_idx] = False
    df_clean = df[clean_mask].reset_index(drop=True)

    print(f"      Samples remaining: {len(df_clean):,} (removed {n_issues:,})")
    print("      Clean class distribution:")
    vc_clean = df_clean["label"].value_counts().sort_index()
    for lbl, cnt in vc_clean.items():
        name = {0: "negative", 1: "neutral", 2: "positive"}[lbl]
        print(f"        Class {lbl} ({name}): {cnt:,} ({100*cnt/len(df_clean):.1f}%)")

    # ── Step 5: Class-aware oversampling for balance ───────────────
    print(f"\n[5/5] Re-balancing to max imbalance ratio {TARGET_RATIO}x...")

    min_count = vc_clean.min()
    max_count = vc_clean.max()
    current_ratio = max_count / min_count
    print(f"      Current imbalance ratio: {current_ratio:.2f}x")

    if current_ratio > TARGET_RATIO:
        # Target: bring all classes up to TARGET_RATIO * min_count
        target_count = int(min_count * TARGET_RATIO)
        parts = []
        for lbl in sorted(df_clean["label"].unique()):
            class_df = df_clean[df_clean["label"] == lbl]
            if len(class_df) < target_count:
                # Oversample by repeating samples
                extra_needed = target_count - len(class_df)
                oversampled = class_df.sample(
                    n=extra_needed, replace=True, random_state=RANDOM_SEED
                )
                class_df = pd.concat([class_df, oversampled], ignore_index=True)
                print(f"      Class {lbl}: oversampled {extra_needed:,} samples → {len(class_df):,} total")
            else:
                print(f"      Class {lbl}: {len(class_df):,} samples (no change needed)")
            parts.append(class_df)

        df_final = pd.concat(parts, ignore_index=True).sample(
            frac=1, random_state=RANDOM_SEED
        ).reset_index(drop=True)
    else:
        print(f"      Already balanced (ratio {current_ratio:.2f}x ≤ {TARGET_RATIO}x). No oversampling needed.")
        df_final = df_clean

    print(f"\n      Final dataset size: {len(df_final):,}")
    print("      Final class distribution:")
    vc_final = df_final["label"].value_counts().sort_index()
    for lbl, cnt in vc_final.items():
        name = {0: "negative", 1: "neutral", 2: "positive"}[lbl]
        print(f"        Class {lbl} ({name}): {cnt:,} ({100*cnt/len(df_final):.1f}%)")

    final_ratio = vc_final.max() / vc_final.min()
    print(f"      Final imbalance ratio: {final_ratio:.2f}x")

    # ── Save ──────────────────────────────────────────────────────
    print(f"\n  Saving to {OUTPUT_PATH}...")
    table = pa.Table.from_pandas(df_final[["text", "label"]])
    pq.write_table(table, OUTPUT_PATH)

    print("\n" + "=" * 60)
    print("  Cleaning Complete!")
    print(f"  Original:  {len(df):,} samples")
    print(f"  Cleaned:   {len(df_clean):,} samples (removed {n_issues:,} noisy labels)")
    print(f"  Final:     {len(df_final):,} samples (after rebalancing)")
    print(f"  Saved to:  {OUTPUT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()

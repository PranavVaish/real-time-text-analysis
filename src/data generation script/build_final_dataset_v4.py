import json
import unicodedata
from pathlib import Path
from typing import cast
import pandas as pd
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42

OUTPUT_DIR = Path("data/final_dataset_v4")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================================
# Utility functions
# ==========================================================
def clean_dataframe(df, source_name):
    df = df.copy()
    df.dropna(subset=["text", "label"], inplace=True)
    
    from refine_data import clean_for_semantics
    
    df["text"] = (
        df["text"]
        .astype(str)
        .apply(clean_for_semantics)
    )
    df = df[df["text"] != ""]
    df["label"] = df["label"].astype(int)
    df["source"] = source_name
    return df

def remove_conflicting_labels(df):
    initial_len = len(df)
    
    # Create normalized deduplication key
    df["dedup_key"] = df["text"].str.lower()
    
    # Count unique labels per text (case-insensitive)
    n_labels = df.groupby("dedup_key")["label"].nunique()
    bad_texts = n_labels[n_labels > 1].index
    
    df = df[~df["dedup_key"].isin(bad_texts)].copy()
    
    removed = initial_len - len(df)
    print(f"Removed {removed} samples due to conflicting labels.")
    return df, removed

# ==========================================================
# Load Datasets
# ==========================================================
print("Loading core datasets...")

# 1. TweetEval
tweet_eval = load_dataset("cardiffnlp/tweet_eval", "sentiment")
tweet_df = pd.concat([
    cast(pd.DataFrame, tweet_eval["train"].to_pandas()),
    cast(pd.DataFrame, tweet_eval["validation"].to_pandas()),
    cast(pd.DataFrame, tweet_eval["test"].to_pandas())
], ignore_index=True)[["text", "label"]]
tweet_df = clean_dataframe(tweet_df, "tweet_eval")

# Save the original TweetEval test set for Benchmark Split
benchmark_test_df = clean_dataframe(cast(pd.DataFrame, tweet_eval["test"].to_pandas())[["text", "label"]], "tweet_eval_benchmark")
benchmark_test_df.to_parquet(OUTPUT_DIR / "benchmark_test.parquet", index=False)

# 2. Amazon
amazon = load_dataset("waseemrazakhan/amazon-sentiment-3way")
amazon_df = cast(pd.DataFrame, amazon["train"].to_pandas())[["text", "label"]]
amazon_df = clean_dataframe(amazon_df, "amazon")

# 3. Semantic Boost
semantic_df = pd.read_csv("data/semantic_boost.csv")[["text", "label"]]
semantic_df = clean_dataframe(semantic_df, "semantic_boost")

print("Merging core datasets...")
master_df = pd.concat([tweet_df, amazon_df, semantic_df], ignore_index=True)

# Global Duplicate Removal using robust key
master_df["dedup_key"] = master_df["text"].str.lower()
master_df.drop_duplicates(subset=["dedup_key", "label"], inplace=True)
master_df, _ = remove_conflicting_labels(master_df)

# ==========================================================
# Balancing with Auxiliary Datasets
# ==========================================================
print("\n--- Balancing Dataset ---")
TARGET_COUNT = 27000

counts = master_df["label"].value_counts().to_dict()
print(f"Core Counts: {counts}")

# Load Reddit
reddit_df = pd.read_csv("data/Test_Reddit_Data.csv")
reddit_df.rename(columns={"category": "label"}, inplace=True)
reddit_df = reddit_df.dropna(subset=["text", "label"])
reddit_df["label"] = reddit_df["label"].astype(int) + 1  # -1->0, 0->1, 1->2

# Load Twitter
twitter_df = pd.read_csv("data/Twitter_Data.csv")
twitter_df.rename(columns={"sentiment": "label"}, inplace=True)
twitter_df = twitter_df.dropna(subset=["text", "label"])
twitter_df["label"] = twitter_df["label"].astype(int) + 1  # -1->0, 0->1, 1->2

aux_df = pd.concat([reddit_df, twitter_df], ignore_index=True)
aux_df["source"] = "auxiliary_reddit_twitter"

aux_df["text"] = aux_df["text"].astype(str)
aux_df["dedup_key"] = aux_df["text"].str.lower()

# Remove texts already in master_df
aux_df = aux_df[~aux_df["dedup_key"].isin(master_df["dedup_key"])]

sampled_dfs = [master_df]

for label in [0, 1, 2]:
    current_count = counts.get(label, 0)
    deficit = TARGET_COUNT - current_count
    
    if deficit > 0:
        pool = aux_df[aux_df["label"] == label]
        if len(pool) >= deficit:
            sampled = pool.sample(n=deficit, random_state=RANDOM_SEED)
        else:
            print(f"Warning: Not enough aux data for label {label}. Taking all {len(pool)}.")
            sampled = pool
        
        # Clean only the sampled auxiliary data to save massive compute time
        sampled = clean_dataframe(sampled, "auxiliary_reddit_twitter")
        sampled_dfs.append(sampled)
        print(f"Added {len(sampled)} auxiliary samples for label {label}.")
    elif deficit < 0:
        print(f"Label {label} already exceeds target by {-deficit}.")
        # To perfectly balance, we can downsample the master_df for this class
        # But we won't throw away TweetEval data. We will just keep it. Or we can downsample to 27k exactly.
        pass

print("Finalizing Balanced Dataset...")
master_df = pd.concat(sampled_dfs, ignore_index=True)

# One last conflict removal after injection
master_df["dedup_key"] = master_df["text"].str.lower()
master_df.drop_duplicates(subset=["dedup_key", "label"], inplace=True)
master_df, _ = remove_conflicting_labels(master_df)
master_df.drop(columns=["dedup_key"], inplace=True)

print(f"Balanced Dataset Counts:\n{master_df['label'].value_counts()}")

# ==========================================================
# Global Stratified Split
# ==========================================================
print("\nPerforming global stratified split...")
master_df["stratify_key"] = master_df["source"] + "_" + master_df["label"].astype(str)

counts = master_df["stratify_key"].value_counts()
valid_keys = counts[counts > 2].index
master_df = master_df[master_df["stratify_key"].isin(valid_keys)]

train_df, temp_df = train_test_split(
    master_df, test_size=0.20, random_state=RANDOM_SEED, stratify=master_df["stratify_key"]
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_df["stratify_key"]
)

for df in [train_df, val_df, test_df]:
    df.drop(columns=["stratify_key"], inplace=True)

# ==========================================================
# Leakage Verification
# ==========================================================
train_texts = set(train_df["text"].str.lower())
val_texts = set(val_df["text"].str.lower())
test_texts = set(test_df["text"].str.lower())

assert len(train_texts.intersection(val_texts)) == 0, "Leakage detected: Train ∩ Validation > 0"
assert len(train_texts.intersection(test_texts)) == 0, "Leakage detected: Train ∩ Test > 0"
assert len(val_texts.intersection(test_texts)) == 0, "Leakage detected: Validation ∩ Test > 0"
print("Leakage verification passed: No overlapping samples.")

# ==========================================================
# Diagnostics
# ==========================================================
def get_distribution_stats(df):
    stats = {}
    label_dist = df["label"].value_counts(normalize=True).to_dict()
    stats["labels"] = {str(k): round(v, 4) for k, v in label_dist.items()}
    source_dist = df["source"].value_counts(normalize=True).to_dict()
    stats["sources"] = {str(k): round(v, 4) for k, v in source_dist.items()}
    lens = df["text"].str.len()
    stats["text_length"] = {
        "mean": round(float(lens.mean()), 2),
        "median": round(float(lens.median()), 2)
    }
    return stats

report = {
    "Train": get_distribution_stats(train_df),
    "Validation": get_distribution_stats(val_df),
    "Test": get_distribution_stats(test_df)
}

import os
os.makedirs("results/distribution", exist_ok=True)
with open("results/distribution/dataset_statistics.json", "w") as f:
    json.dump({"distribution_report": report}, f, indent=4)

# ==========================================================
# Save Output
# ==========================================================
train_df.to_parquet(OUTPUT_DIR / "train.parquet", index=False)
val_df.to_parquet(OUTPUT_DIR / "validation.parquet", index=False)
test_df.to_parquet(OUTPUT_DIR / "test.parquet", index=False)

print("V4 Balanced Dataset generated successfully.")

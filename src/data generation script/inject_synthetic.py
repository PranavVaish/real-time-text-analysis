import pandas as pd
from pathlib import Path
import os
import sys

# Add src to path so we can import refine_data
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from refine_data import clean_for_semantics

def main():
    print("Loading synthetic data...")
    try:
        synthetic_df = pd.read_csv("data/chatgpt_synthetic.csv")
    except FileNotFoundError:
        print("Error: data/chatgpt_synthetic.csv not found!")
        return

    # Basic cleanup
    synthetic_df.dropna(subset=["text", "label"], inplace=True)
    synthetic_df["label"] = synthetic_df["label"].astype(int)
    synthetic_df["source"] = "synthetic_chatgpt"

    print("Refining synthetic text using ftfy...")
    synthetic_df["text"] = synthetic_df["text"].astype(str).apply(clean_for_semantics)
    synthetic_df = synthetic_df[synthetic_df["text"] != ""]

    print(f"Synthetic data processed: {len(synthetic_df)} rows.")

    print("Loading existing train.parquet...")
    train_path = Path("data/final_dataset_v4/train.parquet")
    train_df = pd.read_parquet(train_path)

    initial_len = len(train_df)

    print("Merging and shuffling...")
    merged_df = pd.concat([train_df, synthetic_df], ignore_index=True)
    
    # Shuffle randomly (frac=1)
    merged_df = merged_df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"Dataset grew from {initial_len} to {len(merged_df)} rows.")
    
    merged_df.to_parquet(train_path, index=False)
    print("Saved merged dataset back to train.parquet successfully.")

if __name__ == "__main__":
    main()

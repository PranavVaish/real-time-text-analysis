import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader
from datasets import Dataset
from cleanlab.filter import find_label_issues
from tqdm import tqdm
import os
import argparse

def main():
    parser = argparse.ArgumentParser(description="Find label issues with Cleanlab")
    parser.add_argument("--input", default="data/final_dataset_v4/train.parquet")
    parser.add_argument("--output", default="data/final_dataset_v4/train_cleaned.parquet")
    parser.add_argument("--model_path", default="models/transformer")
    args = parser.parse_args()

    print(f"Loading dataset: {args.input}")
    df = pd.read_parquet(args.input)
    labels = df["label"].values

    print(f"Loading model: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    print("Tokenizing data...")
    ds = Dataset.from_pandas(df[["text", "label"]])
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
    
    tokenized_ds = ds.map(tokenize_function, batched=True)
    tokenized_ds.set_format("torch", columns=["input_ids", "attention_mask"])
    
    dataloader = DataLoader(tokenized_ds, batch_size=32)
    
    print("Computing probabilities...")
    pred_probs = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            pred_probs.append(probs)
            
    pred_probs = np.vstack(pred_probs)
    
    print("Running Cleanlab...")
    # find_label_issues returns a boolean mask indicating which examples have label issues
    issues = find_label_issues(
        labels=labels,
        pred_probs=pred_probs,
        return_indices_ranked_by='self_confidence'
    )
    
    # Cleanlab returns a sorted array of indices with issues
    print(f"\nFound {len(issues)} likely label errors out of {len(df)} rows.")
    
    # Let's show the top 5 worst labels
    print("\nTop 5 Most Confident Label Errors:")
    for idx in issues[:5]:
        row = df.iloc[idx]
        print(f"Text: {row['text']}")
        print(f"Given Label: {row['label']} | Predicted Probabilities: {pred_probs[idx]}")
        print("-" * 50)
        
    print(f"\nDropping {len(issues)} mislabeled rows...")
    df_cleaned = df.drop(index=issues).reset_index(drop=True)
    
    print(f"Saving cleaned dataset to {args.output}")
    df_cleaned.to_parquet(args.output, index=False)
    
    print("Done!")

if __name__ == "__main__":
    main()

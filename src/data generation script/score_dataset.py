import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
        
    def __getitem__(self, idx):
        return str(self.texts[idx]), int(self.labels[idx])

def main():
    print("Loading dataset...")
    df = pd.read_parquet("data/final_dataset_v4/train.parquet")
    
    print("Loading model and tokenizer...")
    model_path = "models/transformer"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    dataset = TextDataset(df['text'].tolist(), df['label'].tolist(), tokenizer)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=False)
    
    all_losses = []
    
    print("Scoring dataset difficulty (loss)...")
    with torch.no_grad():
        for batch_texts, batch_labels in tqdm(dataloader):
            batch_labels = batch_labels.to(device)
            inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            outputs = model(**inputs)
            logits = outputs.logits
            
            # Calculate loss per item without reducing
            loss = F.cross_entropy(logits, batch_labels, reduction='none')
            all_losses.extend(loss.cpu().numpy().tolist())
            
    df['difficulty_loss'] = all_losses
    
    print("Sorting dataset by difficulty (Easy -> Hard)...")
    df = df.sort_values(by='difficulty_loss', ascending=True).reset_index(drop=True)
    
    # Save it back
    df.to_parquet("data/final_dataset_v4/train.parquet", index=False)
    print("Curriculum dataset saved successfully!")

if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import time

def main():
    print("Loading dataset...")
    df = pd.read_parquet("data/final_dataset_v4/train.parquet")
    
    print("Loading SentenceTransformer model ('all-MiniLM-L6-v2')...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Encoding texts into high-dimensional vectors...")
    start = time.time()
    # normalize_embeddings=True makes the inner product equal to cosine similarity
    embeddings = model.encode(df['text'].tolist(), batch_size=256, show_progress_bar=True, normalize_embeddings=True)
    print(f"Encoded in {time.time()-start:.2f} seconds.")
    
    print("Building FAISS Index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner Product Index
    
    # FAISS is heavily optimized for float32
    embeddings = np.array(embeddings, dtype=np.float32)
    index.add(embeddings)
    
    print("Executing global similarity search (Threshold: 0.95)...")
    radius = 0.95
    # range_search returns all pairs within the radius
    lims, D, I = index.range_search(embeddings, radius)
    
    to_drop = set()
    print("Processing clustered semantic duplicates...")
    for i in range(len(df)):
        if i in to_drop:
            continue
            
        start_idx = lims[i]
        end_idx = lims[i+1]
        neighbors = I[start_idx:end_idx]
        
        for neighbor in neighbors:
            # We keep the first instance of a concept (i) and flag all other occurrences (neighbor > i)
            if neighbor != i and neighbor > i:
                to_drop.add(neighbor)
                
    print(f"\n--- FAISS Results ---")
    print(f"Found {len(to_drop)} semantic duplicates!")
    
    df_cleaned = df.drop(index=list(to_drop)).reset_index(drop=True)
    print(f"Cleaned dataset size: {len(df_cleaned)}")
    
    df_cleaned.to_parquet("data/final_dataset_v4/train.parquet", index=False)
    print("Saved semantically deduplicated dataset back to train.parquet.")

if __name__ == "__main__":
    main()

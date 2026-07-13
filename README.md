# 🚀 Real-Time Sentiment Analysis Pipeline

A production-style **real-time customer feedback intelligence system** built using **Apache Kafka, Transformer-based NLP, Streamlit, and Power BI Desktop**.

---

## 🧠 Overview

This project processes streaming text data in real-time, performs deep-learning sentiment analysis using a fine-tuned `roberta-base` Transformer, and visualizes insights through live dashboards.

It follows **Kappa Architecture** — a unified streaming pipeline with no batch processing layer.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              DATA INGESTION LAYER                              │
│                                                                                 │
│   ┌───────────────────┐          ┌───────────────────────────┐                  │
│   │   producer.py      │          │   stream_data.py           │                  │
│   │   (Manual Input)   │          │   (Automated Simulator)    │                  │
│   │                    │          │                            │                  │
│   │ • Terminal UI      │          │ • Reads test.parquet       │                  │
│   │ • User types text  │          │ • Streams 8,999 messages   │                  │
│   │ • JSON + UUID      │          │ • Configurable delay       │                  │
│   └────────┬──────────┘          └─────────────┬─────────────┘                  │
│            │                                    │                                │
│            └──────────────┬─────────────────────┘                                │
│                           ▼                                                      │
│              ┌────────────────────────┐                                           │
│              │     Apache Kafka       │                                           │
│              │  (Docker Container)    │                                           │
│              │                        │                                           │
│              │ • Broker: localhost:9092│                                           │
│              │ • Topic: customer_      │                                           │
│              │   feedback             │                                           │
│              │ • Zookeeper: :2181     │                                           │
│              └───────────┬────────────┘                                           │
└──────────────────────────┼───────────────────────────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                           PROCESSING LAYER (GPU)                                │
│                                                                                  │
│   ┌────────────────────────────────────────────────────────────────────────┐      │
│   │                      consumer.py                                      │      │
│   │                                                                       │      │
│   │   1. Kafka Consume  ─── Poll messages from topic                      │      │
│   │   2. Schema Validate ── Pydantic (FeedbackMessage)                    │      │
│   │   3. AI Inference   ─── roberta-base on CUDA (RTX 3050)              │      │
│   │        │                                                              │      │
│   │        ├── sentiment      (negative / neutral / positive)             │      │
│   │        ├── confidence     (0.0 – 1.0)                                 │      │
│   │        ├── prob_negative  (softmax probability)                       │      │
│   │        ├── prob_neutral   (softmax probability)                       │      │
│   │        ├── prob_positive  (softmax probability)                       │      │
│   │        └── latency_ms    (inference time)                             │      │
│   │                                                                       │      │
│   │   4. SQLite Write   ─── PredictionRecord → sentiment_results table    │      │
│   └────────────────────────────────────────────────────────────────────────┘      │
│                                                                                  │
└──────────────────────────────────┬───────────────────────────────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                             STORAGE LAYER                                        │
│                                                                                  │
│   ┌────────────────────────────────────────────────────────────────────────┐      │
│   │              SQLite Database (data/feedback.db)                        │      │
│   │              Table: sentiment_results                                  │      │
│   │                                                                       │      │
│   │  Columns: id | raw_text | sentiment | sentiment_label |               │      │
│   │           confidence | prob_negative | prob_neutral |                  │      │
│   │           prob_positive | latency_ms | model_version |                 │      │
│   │           created_at                                                   │      │
│   └────────────────────────────────┬───────────────────────────────────────┘      │
│                                    │                                             │
└────────────────────────────────────┼─────────────────────────────────────────────┘
                                     │
                        ┌────────────┴────────────┐
                        ▼                         ▼
┌──────────────────────────────┐  ┌──────────────────────────────┐
│   STREAMLIT DASHBOARD        │  │   POWER BI DESKTOP           │
│   (app.py)                   │  │   (via SQLite ODBC)          │
│                              │  │                              │
│ • KPI Cards                  │  │ • KPI Cards                  │
│ • Sentiment Bar Chart        │  │ • Pie/Donut Chart            │
│ • Live Feedback Stream       │  │ • Timeline (Line Chart)      │
│ • Auto-Refresh (toggle)      │  │ • Data Table                 │
│ • CSV Export                 │  │ • Interactive Slicers        │
│ • Manual Refresh Button      │  │ • Manual Refresh             │
└──────────────────────────────┘  └──────────────────────────────┘
```

---

## 📊 Model Performance

### Training Pipeline

The model was trained on a multi-source dataset that was rigorously cleaned using **Confident Learning (Cleanlab)**:

| Stage | Samples | Details |
|---|---|---|
| Original Dataset | 65,760 | Multi-source: TweetEval (66.5%), Amazon Reviews (27.5%), Reddit/Twitter (5.8%) |
| After Cleanlab Cleaning | 58,185 | Removed **7,575 noisy labels** (11.5% of dataset) |
| After Rebalancing | 61,402 | Final imbalance ratio: **1.03x** (near-perfect balance) |

<details>
<summary>🧹 How Confident Learning (Cleanlab) Works — Code Walkthrough</summary>

#### The Problem
Real-world datasets aggregated from multiple sources (TweetEval, Amazon, Reddit) inevitably contain **mislabeled samples** — a tweet labeled "positive" that is actually sarcastic, or a neutral review tagged "negative". Training a deep learning model on these noisy labels degrades accuracy and teaches the model incorrect patterns.

#### The Solution: Confident Learning
[Cleanlab](https://github.com/cleanlab/cleanlab) implements the **Confident Learning** algorithm (Northcutt et al., 2021) to automatically detect and remove mislabeled data **without any manual review**.

#### Step-by-Step Pipeline (`src/clean_dataset.py`)

**Step 1 — Load & Validate Data**
Load the raw 65,760-sample training set from Parquet. Strip whitespace, drop empty rows, and ensure labels are integers (0=negative, 1=neutral, 2=positive).

**Step 2 — Generate Out-of-Fold Predicted Probabilities**
A lightweight **TF-IDF + Logistic Regression** pipeline is trained using **5-fold Stratified Cross-Validation**. For each fold, the model is trained on 4 folds and predicts class probabilities on the held-out fold. This produces an `(N, 3)` probability matrix where every sample has predictions from a model that *never saw it during training* — critical for unbiased noise detection.

```python
# TF-IDF (uni+bigram, 100K features) → Logistic Regression (SAGA solver)
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=100_000, sublinear_tf=True)),
    ("clf",   LogisticRegression(C=1.0, max_iter=1000, solver="saga")),
])
pred_probs = cross_val_predict(pipeline, X, y, cv=5, method="predict_proba")
```

**Step 3 — Identify Label Issues via Confident Learning**
Cleanlab's `find_label_issues()` compares the given labels against the predicted probabilities. It constructs a **confident joint** (a matrix estimating the joint distribution of noisy vs. true labels), then flags samples where the model is confidently *disagreeing* with the given label. The `prune_by_noise_rate` filter ensures only the statistically most likely errors are flagged.

```python
label_issues_idx = find_label_issues(
    labels=y,
    pred_probs=pred_probs,
    return_indices_ranked_by="self_confidence",
    filter_by="prune_by_noise_rate",
)
# Result: 7,575 mislabeled samples identified (11.5%)
```

**Step 4 — Remove Noisy Samples**
All 7,575 flagged samples are removed from the training set, leaving 58,185 clean samples.

**Step 5 — Class-Aware Rebalancing**
After removing noisy labels, the class distribution becomes slightly imbalanced. The pipeline applies targeted oversampling (random duplication) to underrepresented classes until no class exceeds **1.15x** the size of the smallest class. Final result: 61,402 samples with a near-perfect **1.03x** imbalance ratio.

```python
# Oversample minority classes to within 1.15x of the largest class
Class 0 (negative): 17,598 → 20,237 (+2,639 oversampled)
Class 1 (neutral):  19,659 → 20,237 (+578 oversampled)
Class 2 (positive): 20,928 (unchanged — largest class)
```

#### Impact
This cleaning pipeline directly contributed to the model jumping from **79.36%** (trained on noisy data) to **80.15%** accuracy (trained on cleaned data), with the biggest improvement in the **Neutral** class where label noise was most ambiguous.

</details>

### Model Comparison

| Model | Accuracy | Macro F1 | MCC |
|---|---|---|---|
| TF-IDF + Logistic Regression (v1) | ~72% | ~0.71 | ~0.58 |
| `distilroberta-base` (v2) | 79.36% | 0.7934 | 0.6920 |
| **`roberta-base` + Cleanlab (v3)** | **80.15%** | **0.8017** | **0.7018** |

### Per-Class Results (v3 — Active Model)

```
              precision    recall  f1-score   support

    negative       0.84      0.85      0.84      2698
     neutral       0.71      0.75      0.73      2929
    positive       0.86      0.81      0.83      3372

    accuracy                           0.80      8999
   macro avg       0.80      0.80      0.80      8999
weighted avg       0.80      0.80      0.80      8999
```

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

---

## ⚡ Key Features

- 🔄 Real-time streaming using **Apache Kafka**
- 🧹 Advanced data cleaning via **Confident Learning (Cleanlab)** — removed 7,575 noisy labels (11.5%)
- 🧠 Fine-tuned **`roberta-base`** Transformer (125M parameters, 80.15% accuracy)
- 🎯 Confidence scores and per-class probabilities on every prediction
- 💾 **SQLite** for persistent storage with schema validation
- 📊 Live dashboard using **Streamlit** (auto-refresh, manual refresh, CSV export)
- 📈 **Power BI Desktop** integration via SQLite ODBC connector
- 🔁 Streaming simulator for automated real-time data generation
- 📥 One-click CSV log download from the Streamlit dashboard

---

## 📈 Dashboards

### Streamlit Dashboard (Real-Time)

![Streamlit Dashboard](Streamlit%20dashboard.png)

The Streamlit dashboard provides:
- **KPI Cards** — Total messages, positive/neutral/negative counts
- **Sentiment Distribution** — Live bar chart
- **Live Feedback Stream** — Color-coded scrollable message log with timestamps
- **Sidebar Controls** — Auto-refresh toggle, refresh interval slider, manual refresh button
- **CSV Export** — Download complete prediction logs
- **Info Panel** — Expandable section explaining the architecture and metrics

### Power BI Dashboard

![Power BI Dashboard](PowerBI%20Dashboard.png)

The Power BI Desktop dashboard connects to the same SQLite database via ODBC and provides:
- **KPI Cards** — Total feedback count, average AI confidence
- **Sentiment Distribution** — Interactive pie/donut chart
- **Timeline** — Sentiment trend over time (line chart)
- **Live Stream Table** — Scrollable feed of recent predictions
- **Interactive Slicers** — Filter the entire dashboard by sentiment class

---

## 🧩 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Streaming | Apache Kafka (Docker) |
| ML Model | `roberta-base` (HuggingFace Transformers) |
| Data Cleaning | Cleanlab (Confident Learning) |
| Storage | SQLite |
| Dashboard | Streamlit |
| BI Integration | Power BI Desktop + SQLite ODBC |
| Training Infra | PyTorch + HuggingFace Trainer |
| GPU | NVIDIA GeForce RTX 3050 4GB Laptop GPU |

---

## 📂 Project Structure

```
real-time-text-analysis/
│
├── src/
│   ├── __init__.py
│   ├── config.py                  # Central config (reads .env, validates GPU/paths)
│   ├── schemas.py                 # Pydantic message schema
│   ├── consumer.py                # Kafka consumer + roberta-base inference
│   ├── producer.py                # Manual input Kafka producer
│   ├── clean_dataset.py           # Confident Learning data cleaning pipeline
│   ├── train_transformer.py       # Transformer fine-tuning pipeline
│   ├── distill_model.py           # Knowledge distillation (experimental)
│   ├── test.py                    # Quick inference test script
│   │
│   ├── inference/
│   │   └── transformer_inferencer.py   # Model inference wrapper (GPU/CPU)
│   │
│   ├── dashboard/
│   │   └── app.py                 # Streamlit live dashboard
│   │
│   ├── simulator/
│   │   └── stream_data.py         # Automated real-time data simulator
│   │
│   ├── storage/
│   │   ├── db__init.py            # SQLite DB initialization & schema
│   │   └── db_writer.py           # SQLite write operations
│   │
│   └── data generation script/
│       ├── build_final_dataset_v4.py   # Multi-source dataset builder
│       ├── cleanlab_filter.py          # Cleanlab filtering utilities
│       ├── inject_synthetic.py         # Synthetic data injection
│       ├── refine_data.py              # Data refinement
│       ├── score_dataset.py            # Dataset quality scoring
│       └── semantic_dedup.py           # Semantic deduplication
│
├── data/                          # (gitignored — too large)
│   ├── feedback.db                #   SQLite database (created at runtime)
│   └── final_dataset_v4/
│       ├── train.parquet          #   Original training set (65,760 rows)
│       ├── train_superclean.parquet   # Cleanlab-cleaned set (61,402 rows)
│       ├── validation.parquet
│       └── test.parquet
│
├── models/                        # (weights gitignored — config/tokenizer tracked)
│   ├── roberta_base_v1/           #   roberta-base v3 (80.15%) ← ACTIVE MODEL
│   ├── transformer/               #   distilroberta-base v2 (79.36%) — NOT IN USE (preserved)
│   └── student_minilm/            #   Distilled MiniLM (experimental) — NOT IN USE (preserved)
│
├── results/
│   ├── classification_report.txt  # Per-class precision/recall/F1
│   ├── confusion_matrix.png       # Visual confusion matrix
│   └── distribution/
│       └── dataset_statistics.json    # Train/Val/Test distribution stats
│
├── cleanoutput.txt                # Cleanlab pipeline output log
├── PowerBI Dashboard.png          # Power BI Dashboard screenshot
├── docker-compose.yml             # Kafka + Zookeeper Docker setup
├── requirements.txt               # Python dependencies
├── requirements-transformer.txt   # Transformer-specific dependencies
└── .gitignore
```

---

## ⚙️ Setup Instructions

### 1️⃣ Clone Repository

```bash
git clone https://github.com/PranavVaish/real-time-text-analysis.git
cd real-time-text-analysis
```

### 2️⃣ Setup Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 3️⃣ Configure Environment

Create a `.env` file (see `.env.example` for reference):
```env
KAFKA_BROKER=localhost:9092
KAFKA_TOPIC=customer_feedback
MODEL_DIR=models/roberta_base_v1
SQLITE_DB_PATH=data/feedback.db
```

### 4️⃣ Start Kafka (Docker)

```bash
docker start zookeeper kafka
```

> First time? Run `docker-compose up -d` to create the containers.

---

## 🚀 Run the Pipeline

Open **3 separate terminals** and run each command:

**Terminal 1 — Kafka Consumer (Inference Engine)**
```bash
venv\Scripts\python.exe -m src.consumer
```

**Terminal 2 — Data Simulator (Auto-generates streaming data)**
```bash
venv\Scripts\python.exe -m src.simulator.stream_data
```

**Terminal 3 — Live Streamlit Dashboard**
```bash
streamlit run src/dashboard/app.py
```

> Or use the Producer for manual text input:
> ```bash
> venv\Scripts\python.exe -m src.producer
> ```

---

## 🤖 Model Training (Optional — model is pre-trained)

**Step 1 — Clean the dataset using Confident Learning:**
```bash
venv\Scripts\python.exe -m src.clean_dataset
```

**Step 2 — Fine-tune roberta-base:**
```bash
venv\Scripts\python.exe -m src.train_transformer
```

---

## 📈 Power BI Desktop Integration

Power BI Desktop can connect directly to the SQLite database via the free **SQLite ODBC Driver**. No paid Power BI account or API is required.

### Setup Steps:
1. Download and install the [SQLite ODBC Driver (64-bit)](http://www.ch-werner.de/sqliteodbc/sqliteodbc_w64.exe)
2. Open **ODBC Data Sources (64-bit)** → System DSN → Add → SQLite3 ODBC Driver
3. Set **Data Source Name** to `SentimentDB` and **Database Name** to `data/feedback.db`
4. Open Power BI Desktop → **Get Data** → **ODBC** → Select `SentimentDB`
5. Load the `sentiment_results` table
6. Build your visuals and click **Refresh** to pull live data

---

## 👨‍💻 Author

**Pranav Vaish**
🔗 LinkedIn: https://www.linkedin.com/in/pranavvaish20
💻 GitHub: https://github.com/PranavVaish

---

## 🔮 Future Improvements

- Aspect-Based Sentiment Analysis (ABSA) for fine-grained feedback
- Kafka topic partitioning for horizontal scaling
- Docker Compose full-stack deployment (Kafka + Consumer + Streamlit)
- REST API endpoint for on-demand inference
- Power BI auto-refresh via Power Automate
# 🚀 Real-Time Sentiment Analysis Pipeline

A production-style **real-time customer feedback intelligence system** built using **Apache Kafka, NLP, Machine Learning, and Streamlit**.

---

## 🧠 Overview

This project processes streaming text data in real-time, performs sentiment analysis, and visualizes insights through a live dashboard.

It follows **Kappa Architecture**, ensuring a unified streaming pipeline without batch processing.

---

## ⚡ Key Features

- 🔄 Real-time streaming using Apache Kafka  
- 🧹 NLP preprocessing (tokenization, stopword removal, lemmatization)  
- 🧠 TF-IDF + Calibrated Logistic Regression (~90% accuracy)  
- 🎯 Confidence-based neutral sentiment detection  
- 💾 SQLite for persistent storage  
- 📊 Live dashboard using Streamlit  
- 🔁 Streaming simulator for real-time data generation  

---

## 🏗️ Architecture

![Architecture Diagram](architecture.png)

---

## 🧩 Tech Stack

- **Language:** Python 3.11+
- **Streaming:** Apache Kafka (Docker)
- **ML:** Scikit-learn (TF-IDF + Logistic Regression)
- **NLP:** NLTK
- **Storage:** SQLite
- **Dashboard:** Streamlit
- **Data Handling:** Pandas

---

## 📂 Project Structure

```
real-time-text-analytics/
│
├── src/
│   ├── consumer.py              # Kafka consumer + ML inference
│   ├── producer.py              # Manual input producer
│   ├── train_model.py           # Model training pipeline
│
│   ├── dashboard/
│   │   └── app.py               # Streamlit dashboard
│
│   ├── simulator/
│   │   └── stream_data.py       # Real-time data simulation
│
│   ├── storage/
│   │   ├── db_init.py           # DB initialization
│   │   └── db_writer.py         # SQLite write operations
│
│   └── __init__.py
│
├── data/
│   ├── Twitter_Data.csv
│   └── Test_Reddit_Data.csv
│
├── models/
│   ├── sentiment_model.pkl
│   └── vectorizer.pkl
│
├── logs/
│   └── app.log
│
├── architecture.png             # System architecture diagram
├── docker-compose.yml           # Kafka + Zookeeper setup
├── requirements.txt
├── README.md
│
├── .env                         # Environment variables (NOT committed)
├── .gitignore
│
├── sentiment.db                 # SQLite DB (generated, NOT committed)
├── venv/                        # Virtual environment (NOT committed)
├── .ruff_cache/                 # Ruff cache (NOT committed)
```

---

## ⚙️ Setup Instructions

### 1️⃣ Clone Repository

```bash
git clone https://github.com/PranavVaish/real-time-text-analysis.git
cd real-text-analysis
```

---

### 2️⃣ Setup Environment

```bash
python3 -m venv venv
source venv/bin/activate 
pip install -r requirements.txt
```

---

### 3️⃣ Start Kafka

```bash
docker start zookeeper kafka
```

---

### 4️⃣ Run Pipeline

```bash
python -m src.consumer
python -m src.simulator.stream_data
streamlit run src/dashboard/app.py
```

---

## 👨‍💻 Author

**Pranav Vaish**  
🔗 LinkedIn: https://www.linkedin.com/in/pranavvaish20  
💻 GitHub: https://github.com/PranavVaish  

---

## 🚀 Future Improvements

- DistilBERT integration for semantic understanding  
- Kafka scaling with partitions  
- Deployment using Docker Compose  
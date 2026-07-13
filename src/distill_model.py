import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
import evaluate
import numpy as np
import pyarrow.parquet as pq
from datasets import Dataset

from src import config

# ─────────────────────────────────────────────────────────────────────────────
# 1. Custom Distillation Trainer
# ─────────────────────────────────────────────────────────────────────────────
class DistillationTrainer(Trainer):
    def __init__(self, teacher_model, temperature=2.0, alpha=0.5, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.temperature = temperature
        self.alpha = alpha
        self.class_weights = class_weights
        
        # Move teacher and weights to same device as student and set to eval mode
        self.teacher_model.eval()
        self.teacher_model.to(self.args.device)
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(self.args.device)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Extract teacher inputs from the batch
        teacher_inputs = {
            "input_ids": inputs.pop("teacher_input_ids"),
            "attention_mask": inputs.pop("teacher_attention_mask")
        }
        
        # 1. Forward pass through Student
        outputs_student = model(**inputs)
        student_logits = outputs_student.logits

        # 2. Forward pass through Teacher (no gradients)
        with torch.no_grad():
            outputs_teacher = self.teacher_model(**teacher_inputs)
            teacher_logits = outputs_teacher.logits

        # 3. Soft Labels (KL Divergence Loss)
        # Temperature softens the probability distribution so the student learns the nuances
        loss_kd = nn.KLDivLoss(reduction="batchmean")(
            F.log_softmax(student_logits / self.temperature, dim=-1),
            F.softmax(teacher_logits / self.temperature, dim=-1)
        ) * (self.temperature ** 2)

        # 4. Hard Labels (Standard Cross Entropy Loss with Heavy Neutral Penalty)
        labels = inputs.get("labels")
        loss_ce = F.cross_entropy(student_logits, labels, weight=self.class_weights)

        # 5. Hybrid Loss Calculation
        loss = (self.alpha * loss_kd) + ((1. - self.alpha) * loss_ce)

        return (loss, outputs_student) if return_outputs else loss

# ─────────────────────────────────────────────────────────────────────────────
# 2. Main Distillation Pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run_distillation():
    # Model Paths
    TEACHER_MODEL_PATH = config.MODEL_SAVE_PATH # The RoBERTa model we just trained
    STUDENT_CHECKPOINT = "nreimers/MiniLM-L3-H384-uncased"
    STUDENT_SAVE_PATH = "models/student_minilm"

    print(f"Loading Teacher Model from: {TEACHER_MODEL_PATH}")
    teacher_model = AutoModelForSequenceClassification.from_pretrained(
        TEACHER_MODEL_PATH,
        num_labels=config.NUM_LABELS
    )

    print(f"Loading Student Model: {STUDENT_CHECKPOINT}")
    student_model = AutoModelForSequenceClassification.from_pretrained(
        STUDENT_CHECKPOINT,
        num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID
    )

    print("Loading Tokenizers...")
    # The student needs its own tokenizer because it has a different vocab than RoBERTa
    student_tokenizer = AutoTokenizer.from_pretrained(STUDENT_CHECKPOINT)
    teacher_tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL_PATH)

    # ── Load Dataset ──
    print("Loading datasets...")
    train_df = pq.read_table(config.DATASET_PATH).to_pandas()
    val_df = pq.read_table(config.VALIDATION_DATASET_PATH).to_pandas()
    
    # We will use the full 100% training dataset because 25% was not enough
    # for the Student to accurately capture the Teacher's complexities.

    hf_train = Dataset.from_pandas(train_df)
    hf_val = Dataset.from_pandas(val_df)

    def tokenize_function(examples):
        # Tokenize for Student (BERT Vocab)
        student_enc = student_tokenizer(
            examples["text"], padding="max_length", truncation=True, max_length=128
        )
        # Tokenize for Teacher (RoBERTa Vocab)
        teacher_enc = teacher_tokenizer(
            examples["text"], padding="max_length", truncation=True, max_length=128
        )
        
        # Inject teacher tokens into the dataset so the DataCollator passes them to compute_loss
        student_enc["teacher_input_ids"] = teacher_enc["input_ids"]
        student_enc["teacher_attention_mask"] = teacher_enc["attention_mask"]
        return student_enc

    print("Tokenizing data...")
    tokenized_train = hf_train.map(tokenize_function, batched=True)
    tokenized_val = hf_val.map(tokenize_function, batched=True)

    # Convert labels
    def map_labels(example):
        example["labels"] = config.LABEL_ENCODE[example["label"]]
        return example

    tokenized_train = tokenized_train.map(map_labels)
    tokenized_val = tokenized_val.map(map_labels)

    # Metrics
    f1_metric = evaluate.load("f1")
    acc_metric = evaluate.load("accuracy")
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        
        f1 = f1_metric.compute(predictions=predictions, references=labels, average="macro")["f1"]
        acc = acc_metric.compute(predictions=predictions, references=labels)["accuracy"]
        
        return {"f1": f1, "accuracy": acc}

    # ── Training Arguments ──
    training_args = TrainingArguments(
        output_dir=STUDENT_SAVE_PATH,
        num_train_epochs=3,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        learning_rate=5e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        remove_unused_columns=False, # CRITICAL: Don't let Trainer delete our teacher_* columns
        # Speedups
        fp16=config.FP16,
        tf32=True,
        dataloader_num_workers=4,
        report_to="none"
    )

    # ── Custom Class Weights to Fix Teacher's Neutral Flaw ──
    # The Teacher struggles with Neutral. To force the Student to learn it,
    # we heavily penalize errors on Neutral (Class 1) using a 2.5x weight.
    # Order: [Negative, Neutral, Positive]
    custom_class_weights = torch.tensor([1.0, 2.5, 1.0], dtype=torch.float)

    print("Starting Distillation with Hybrid Loss and Neutral Boosting...")
    trainer = DistillationTrainer(
        teacher_model=teacher_model,
        temperature=2.0,  # Soften probabilities heavily
        alpha=0.5,        # 50% Soft Labels, 50% Hard Labels (Hybrid Loss)
        class_weights=custom_class_weights,
        model=student_model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=student_tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    print("Distillation Complete!")
    trainer.save_model(STUDENT_SAVE_PATH)
    student_tokenizer.save_pretrained(STUDENT_SAVE_PATH)

if __name__ == "__main__":
    run_distillation()

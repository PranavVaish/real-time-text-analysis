"""
Train a MiniLM sentiment classifier using TweetEval.

Pipeline:
Train parquet
Validation parquet
Test parquet
+ optional semantic_boost.csv

Model:
sentence-transformers/all-MiniLM-L6-v2
"""

import random
import math
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    ConfusionMatrixDisplay,
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
import matplotlib.pyplot as plt
from src import config

logger = config.get_logger(__name__)

# class WeightedTrainer(Trainer):

#     def __init__(self, *args, class_weights=None, **kwargs):
#         super().__init__(*args, **kwargs)

#         self.class_weights = torch.tensor(
#             class_weights,
#             dtype=torch.float
#         )

#     def compute_loss(
#         self,
#         model,
#         inputs,
#         return_outputs=False,
#         num_items_in_batch=None,
#     ):
#         labels = inputs["labels"]
#         inputs = {
#             k: v
#             for k, v in inputs.items()
#             if k != "labels"
#         }

#         outputs = model(**inputs)

#         logits = outputs.logits

#         loss_fn = torch.nn.CrossEntropyLoss(
#             weight=self.class_weights.to(logits.device)
#         )

#         loss = loss_fn(
#             logits.view(-1, model.config.num_labels),
#             labels.view(-1)
#         )

#         return (
#             (loss, outputs)
#             if return_outputs
#             else loss
#         )
    

def set_seed():
    """Ensure reproducibility."""

    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.RANDOM_SEED)

def load_dataset():
    """
    Load TweetEval train/validation/test splits.

    Optionally augment training data using semantic_boost.csv.
    """

    logger.info("Loading datasets...")

    train_df = pd.read_parquet(config.DATASET_PATH)

    val_df = pd.read_parquet(
        config.VALIDATION_DATASET_PATH
    )

    test_df = pd.read_parquet(
        config.TEST_DATASET_PATH
    )

    logger.info(
        "Loaded TweetEval splits:\n"
        f"Train: {len(train_df)}\n"
        f"Validation: {len(val_df)}\n"
        f"Test: {len(test_df)}"
    )

    return train_df, val_df, test_df

def dataframe_to_dataset(df: pd.DataFrame):

    ds = Dataset.from_pandas(
        df[["text", "label"]]
    )

    return ds

def get_tokenizer():
    """Load tokenizer."""

    logger.info(
        f"Loading tokenizer: {config.MODEL_CHECKPOINT}"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_CHECKPOINT
    )

    return tokenizer

def tokenize_function(examples):
    """
    Tokenize input texts.
    """
    texts = [
        str(x).strip() if x is not None else ""
        for x in examples["text"]
    ]

    return tokenizer(
        texts,
        truncation=True,
        max_length=config.MAX_TOKEN_LENGTH,
    )

def tokenize_dataset(
    train_df,
    val_df,
    test_df
):
    """
    Convert pandas DataFrames to tokenized HuggingFace datasets.
    """

    global tokenizer

    tokenizer = get_tokenizer()

    logger.info(
        "Converting DataFrames to HuggingFace datasets..."
    )
    print("\n========== TRAIN ==========")
    print("\nTRAIN")
    print(train_df["text"].isna().sum())
    print(train_df["text"].map(lambda x: type(x).__name__).value_counts())

    print("\nVALIDATION")
    print(val_df["text"].isna().sum())
    print(val_df["text"].map(lambda x: type(x).__name__).value_counts())

    print("\nTEST")
    print(test_df["text"].isna().sum())
    print(test_df["text"].map(lambda x: type(x).__name__).value_counts())
    for df in [train_df, val_df, test_df]:

        # Remove NaNs
        df.dropna(subset=["text"], inplace=True)

        # Convert to strings
        df["text"] = df["text"].astype(str)

        # Remove empty strings
        df.drop(
            df[df["text"].str.strip() == ""].index,
            inplace=True,
        )

        # Labels must be integers
        df["label"] = df["label"].astype(int)

    train_ds = dataframe_to_dataset(train_df)
    val_ds = dataframe_to_dataset(val_df)
    test_ds = dataframe_to_dataset(test_df)
    
    logger.info("Tokenizing train dataset...")

    tokenized_train = train_ds.map(
        tokenize_function,
        batched=True
    )

    logger.info("Tokenizing validation dataset...")

    tokenized_val = val_ds.map(
        tokenize_function,
        batched=True
    )

    logger.info("Tokenizing test dataset...")

    tokenized_test = test_ds.map(
        tokenize_function,
        batched=True
    )

    # HuggingFace expects "labels"
    tokenized_train = tokenized_train.rename_column(
        "label",
        "labels"
    )

    tokenized_val = tokenized_val.rename_column(
        "label",
        "labels"
    )

    tokenized_test = tokenized_test.rename_column(
        "label",
        "labels"
    )

    columns = [
        "input_ids",
        "attention_mask",
        "labels"
    ]

    tokenized_train.set_format(
        "torch",
        columns=columns
    )

    tokenized_val.set_format(
        "torch",
        columns=columns
    )

    tokenized_test.set_format(
        "torch",
        columns=columns
    )

    return (
        tokenizer,
        tokenized_train,
        tokenized_val,
        tokenized_test
    )

def get_data_collator(tokenizer):

    return DataCollatorWithPadding(
        tokenizer=tokenizer
    )

def build_model():
    """
    Load MiniLM and initialize classification head.
    """

    logger.info(
        f"Loading model architecture: {config.MODEL_CHECKPOINT}"
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_CHECKPOINT,
        num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
        ignore_mismatched_sizes=True,
        use_safetensors=True
    )

    if config.FREEZE_LAYERS > 0:
        logger.info(f"Freezing the first {config.FREEZE_LAYERS} transformer layers...")
        # For DistilRoBERTa/RoBERTa
        if hasattr(model, 'roberta'):
            layers = model.roberta.encoder.layer
            for i in range(min(config.FREEZE_LAYERS, len(layers))):
                for param in layers[i].parameters():
                    param.requires_grad = False
        # For DeBERTa
        elif hasattr(model, 'deberta'):
            layers = model.deberta.encoder.layer
            for i in range(min(config.FREEZE_LAYERS, len(layers))):
                for param in layers[i].parameters():
                    param.requires_grad = False
        else:
            logger.warning("FREEZE_LAYERS is set, but model architecture is not recognized. Freezing skipped.")

    print(type(model))
    print(model)
    print(model.config.id2label)
    print(model.config.label2id)
    print(model.config.hidden_dropout_prob)
    print(model.config.attention_probs_dropout_prob)
    # Freeze lower transformer layers
    base_model = getattr(model, model.base_model_prefix, model)
    if hasattr(base_model, "encoder") and hasattr(base_model.encoder, "layer"):
        for layer in base_model.encoder.layer[:config.FREEZE_LAYERS]:
            for param in layer.parameters():
                param.requires_grad = False
    trainable_params = sum(
    p.numel()
    for p in model.parameters()
        if p.requires_grad
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Trainable params: {trainable_params:,}")
    print(f"Total params: {total_params:,}")
    logger.info(
        f"Froze first {config.FREEZE_LAYERS} encoder layers."
    )
    return model

def compute_metrics(eval_pred):
    """
    Compute accuracy and macro F1.
    """

    logits, labels = eval_pred

    predictions = np.argmax(
        logits,
        axis=-1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )
    mcc = matthews_corrcoef(labels, predictions)
    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro"
        )
    )
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc
    }

def train_model(
    model,
    tokenizer,
    tokenized_train,
    tokenized_val,
    # class_weights,
):
    """
    Train MiniLM using HuggingFace Trainer.
    """
    
    logger.info(
        f"Training on device: {config.DEVICE}"
    )

    if torch.cuda.is_available():
        logger.info(
            f"GPU detected: {torch.cuda.get_device_name(0)}"
        )

    # Dynamic padding
    data_collator = get_data_collator(
        tokenizer
    )

    # Compute warmup steps
    total_steps = (
        math.ceil(
            len(tokenized_train)
            / config.TRAIN_BATCH_SIZE
        )
        * config.NUM_TRAIN_EPOCHS
    )
    
    warmup_steps = int(
        total_steps * config.WARMUP_RATIO
    )

    logger.info(
        f"Total training steps: {total_steps}"
    )

    logger.info(
        f"Warmup steps: {warmup_steps}"
    )

    training_args = TrainingArguments(
        output_dir=config.MODEL_SAVE_PATH,

        # Training
        num_train_epochs=config.NUM_TRAIN_EPOCHS,
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,

        # Batch sizes
        per_device_train_batch_size=config.TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,

        # Warmup
        warmup_steps=warmup_steps,

        # Evaluation and saving
        eval_strategy=config.EVAL_STRATEGY,
        save_strategy=config.SAVE_STRATEGY,

        gradient_accumulation_steps= config.GRADIENT_ACCUMULATION_STEPS,
        label_smoothing_factor=config.LABEL_SMOOTHING_FACTOR,

        load_best_model_at_end=config.LOAD_BEST_MODEL_AT_END,

        metric_for_best_model="f1",
        greater_is_better=True,

        # Logging
        logging_steps=config.LOGGING_STEPS,

        # Mixed precision
        fp16=config.FP16,

        # CPU to GPU Speedups
        dataloader_num_workers=4,
        dataloader_pin_memory=True,

        # Ampere GPU Hardware Acceleration (RTX 30-series)
        tf32=True,

        # Reproducibility
        seed=config.RANDOM_SEED,

        # Keep only best checkpoints
        save_total_limit=2,

        # Disable external tracking
        report_to="none",
    )
    print(config.LABEL_SMOOTHING_FACTOR)
    print(training_args.label_smoothing_factor)
    
    trainer = Trainer(
        model=model,

        args=training_args,

        train_dataset=tokenized_train,

        eval_dataset=tokenized_val,

        # tokenizer=tokenizer,
        # class_weights=class_weights,
        data_collator=data_collator,

        compute_metrics=compute_metrics,
        
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=config.EARLY_STOPPING_PATIENCE
            )
        ],
    )
    batch = next(iter(trainer.get_train_dataloader()))
    batch = {
        k: v.to(model.device)
        for k, v in batch.items()
    }

    with torch.no_grad():
        outputs = model(**batch)

    print(outputs.loss)
    print(outputs.logits.shape)
    print(batch["labels"][:10])
    print(type(trainer))
    logger.info(
        "Starting training loop..."
    )

    trainer.train()
    print(trainer.state.log_history)
    logger.info(
        "Training completed."
    )

    return trainer

def evaluate_model(
    trainer,
    tokenized_test,
):
    """
    Evaluate the best model on the test dataset.
    """

    logger.info(
        "Evaluating best model on test dataset..."
    )

    predictions = trainer.predict(
        tokenized_test
    )

    y_pred = np.argmax(
        predictions.predictions,
        axis=-1
    )

    y_true = predictions.label_ids

    # Metrics
    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    mcc = matthews_corrcoef(
        y_true,
        y_pred
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro"
        )
    )

    logger.info(
        "\n"
        f"Accuracy  : {accuracy:.4f}\n"
        f"Precision : {precision:.4f}\n"
        f"Recall    : {recall:.4f}\n"
        f"Macro F1  : {f1:.4f}\n"
        f"MCC  : {mcc:.4f}"
    )

    print("\n--- Classification Report ------------------------------")
    report = classification_report(
        y_true,
        y_pred,
        target_names=[
            "negative",
            "neutral",
            "positive",
        ]
    )

    import os
    os.makedirs("results", exist_ok=True)
    with open("results/classification_report.txt", "w", encoding="utf-8") as f:
        f.write(str(report))
    
    print(report)

    print(
        "\n--- Confusion Matrix -----------------------------------"
    )
    cm = confusion_matrix(
        y_true,
        y_pred
        )
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "negative",
            "neutral",
            "positive"
        ]
    )

    disp.plot()

    plt.tight_layout()

    plt.savefig(
        "results/confusion_matrix.png"
    )

    plt.close()

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc
    }

def save_artifacts(
    trainer,
    tokenizer,
):
    """
    Save model and tokenizer.
    """

    logger.info(
        f"Saving model to {config.MODEL_SAVE_PATH}"
    )

    trainer.save_model(
        config.MODEL_SAVE_PATH
    )

    tokenizer.save_pretrained(
        config.MODEL_SAVE_PATH
    )

    logger.info(
        "Artifacts saved successfully."
    )

def run():

    logger.info(
        "Starting transformer training pipeline..."
    )
    set_seed()

    # Load datasets
    train_df, val_df, test_df = (
        load_dataset()
    )
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1, 2]),
        y=train_df["label"]
    )

    logger.info("Class weights: %s", class_weights)
    print(train_df["label"].value_counts(normalize=True))
    print(train_df["text"].map(type).value_counts())
    print(val_df["text"].map(type).value_counts())
    print(test_df["text"].map(type).value_counts())
    # Tokenization
    (
        tokenizer,
        tokenized_train,
        tokenized_val,
        tokenized_test,
    ) = tokenize_dataset(
        train_df,
        val_df,
        test_df,
    )

    # Model
    model = build_model()

    # Training
    trainer = train_model(
        model=model,
        tokenizer=tokenizer,
        tokenized_train=tokenized_train,
        tokenized_val=tokenized_val,
        # class_weights=class_weights,
    )

    # Evaluation
    evaluate_model(
        trainer,
        tokenized_test
    )

    # Save artifacts
    save_artifacts(
        trainer,
        tokenizer
    )

    logger.info(
        "Training pipeline completed successfully."
    )

if __name__ == "__main__":
    run()
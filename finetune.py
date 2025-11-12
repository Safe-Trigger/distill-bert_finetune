
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset
from dotenv import load_dotenv
import os
import wandb
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def model_init():
    return DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def fine_tune_model():
    load_dotenv()
    wandb.login(key=os.getenv("WANDB_API_KEY"))
    
    dataset = load_dataset('csv', data_files={'train': 'train.csv', 'test': 'val.csv'})

    
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    
    def tokenize_function(examples):
        return tokenizer(examples['text'], padding='max_length', truncation=True)

    
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    
    training_args = TrainingArguments(
        output_dir='./results',          
        num_train_epochs=3,              
        per_device_train_batch_size=16,  
        per_device_eval_batch_size=64,   
        warmup_steps=500,                
        weight_decay=0.01,               
        logging_dir='./logs',            
        logging_steps=10,
        eval_strategy="epoch",
        report_to="wandb",
        run_name="distilbert-finetune-hyperparameter-search"
    )

    
    trainer = Trainer(
        model=None,
        model_init=model_init,
        args=training_args,                  
        train_dataset=tokenized_datasets['train'],       
        eval_dataset=tokenized_datasets['test'],
        compute_metrics=compute_metrics
    )

    def optuna_hp_space(trial):
        return {
            "learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-4, log=True),
            "num_train_epochs": trial.suggest_int("num_train_epochs", 1, 5),
            "per_device_train_batch_size": trial.suggest_categorical("per_device_train_batch_size", [8, 16, 32, 64]),
        }

    best_trial = trainer.hyperparameter_search(
        direction="maximize",
        backend="optuna",
        hp_space=optuna_hp_space,
        n_trials=10,
        compute_objective=lambda metrics: metrics["eval_accuracy"],
    )

    print(f"Best trial: {best_trial}")

    # Set the best hyperparameters
    for n, v in best_trial.hyperparameters.items():
        setattr(trainer.args, n, v)

    # Train the model with the best hyperparameters
    trainer.train()
    trainer.save_model("./fine_tuned_model_optimized")
    tokenizer.save_pretrained("./fine_tuned_model_optimized")

if __name__ == "__main__":
    fine_tune_model()


import pandas as pd
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def test_model():
    """
    Loads the fine-tuned model and evaluates its performance on the test dataset.
    """
    # Load the fine-tuned model and tokenizer
    model = DistilBertForSequenceClassification.from_pretrained("./fine_tuned_model_optimized")
    tokenizer = DistilBertTokenizer.from_pretrained("./fine_tuned_model_optimized")

    # Load the test dataset from the Excel file
    try:
        xls = pd.ExcelFile('test_dataset/testing_dataset.xlsx')
    except FileNotFoundError:
        print("Error: 'test_dataset/testing_dataset.xlsx' not found.")
        return

    # Combine data from all sheets
    df_list = []
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name)
        if 'Original' in df.columns and 'Need Anonymization' in df.columns:
            df_filtered = df[['Original', 'Need Anonymization']]
            df_list.append(df_filtered)
    
    if not df_list:
        print("Error: No valid data found in the Excel file. Make sure the columns 'Original' and 'Need Anonymization' exist.")
        return

    test_df = pd.concat(df_list, ignore_index=True)
    test_df = test_df.dropna(subset=['Original', 'Need Anonymization'])
    test_df = test_df.rename(columns={'Original': 'text', 'Need Anonymization': 'label'})

    # Convert string labels to integers (0 or 1)
    test_df['label'] = test_df['label'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)

    # Create a Hugging Face Dataset object
    test_dataset = Dataset.from_pandas(test_df)

    # Tokenize the text data
    def tokenize_function(examples):
        return tokenizer(examples['text'], padding='max_length', truncation=True)
    
    tokenized_test_dataset = test_dataset.map(tokenize_function, batched=True)

    # Define a function to compute evaluation metrics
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

    # Configure training arguments for evaluation
    training_args = TrainingArguments(
        output_dir='./results/test_results',
        per_device_eval_batch_size=64,
        do_train=False,
        do_eval=True,
    )

    # Create a Trainer instance
    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=tokenized_test_dataset,
        compute_metrics=compute_metrics,
    )

    # Run the evaluation
    print("Evaluating the model on the test dataset...")
    results = trainer.evaluate()

    # Print the evaluation results
    print("\n--- Test Results ---")
    for key, value in results.items():
        print(f"{key}: {value:.4f}")
    print("--------------------")

    # Generate and save confusion matrix
    predictions = trainer.predict(tokenized_test_dataset)
    y_true = predictions.label_ids
    y_pred = predictions.predictions.argmax(-1)
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Does Not Need', 'Needs'], yticklabels=['Does Not Need', 'Needs'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("\nConfusion matrix saved as 'confusion_matrix.png'")

if __name__ == "__main__":
    test_model()

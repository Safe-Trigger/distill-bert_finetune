
import pandas as pd
import torch
from transformers import DistilBertTokenizer
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import onnxruntime as ort
import numpy as np
from tqdm import tqdm

def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)

def test_onnx_model():
    """
    Loads the ONNX model and evaluates its performance on the test dataset.
    """
    # Load the tokenizer from the optimized model directory
    tokenizer = DistilBertTokenizer.from_pretrained("./fine_tuned_model_optimized")
    
    # Load the ONNX model
    onnx_model_path = "./onnx_model/model.onnx"
    session = ort.InferenceSession(onnx_model_path)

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
        return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=512)
    
    tokenized_test_dataset = test_dataset.map(tokenize_function, batched=True)
    tokenized_test_dataset.set_format(type='numpy', columns=['input_ids', 'attention_mask', 'label'])

    y_true = []
    y_pred = []

    print("Evaluating the ONNX model on the test dataset...")
    for batch in tqdm(tokenized_test_dataset.iter(batch_size=64)):
        input_feed = {
            'input_ids': batch['input_ids'],
            'attention_mask': batch['attention_mask']
        }
        
        outputs = session.run(None, input_feed)
        logits = outputs[0]
        probabilities = softmax(logits)
        predictions = np.argmax(probabilities, axis=1)
        
        y_pred.extend(predictions.tolist())
        y_true.extend(batch['label'].tolist())

    # Calculate metrics
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    acc = accuracy_score(y_true, y_pred)

    # Print the evaluation results
    print("\n--- ONNX Model Test Results ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print("-----------------------------")

    # Generate and save confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Does Not Need', 'Needs'], yticklabels=['Does Not Need', 'Needs'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('ONNX Model Confusion Matrix')
    plt.savefig('confusion_matrix_onnx.png')
    print("Confusion matrix for ONNX model saved as 'confusion_matrix_onnx.png'")

if __name__ == "__main__":
    test_onnx_model()

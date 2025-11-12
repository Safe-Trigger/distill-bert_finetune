
import utils.session
import pandas as pd
import torch
from transformers import AutoTokenizer, DistilBertForSequenceClassification
from datasets import Dataset
import onnxruntime as ort
import numpy as np
import time
from tqdm import tqdm

def benchmark_models():
    """
    Benchmarks the inference speed of the original PyTorch model vs. the ONNX model.
    """
    # --- 1. Load and Prepare Data ---
    print("Loading and preparing test data...")
    tokenizer = AutoTokenizer.from_pretrained("./fine_tuned_model_optimized")
    
    try:
        xls = pd.ExcelFile('test_dataset/testing_dataset.xlsx')
    except FileNotFoundError:
        print("Error: 'test_dataset/testing_dataset.xlsx' not found.")
        return

    df_list = [pd.read_excel(xls, sheet_name) for sheet_name in xls.sheet_names]
    test_df = pd.concat(df_list, ignore_index=True)
    test_df = test_df.dropna(subset=['Original', 'Need Anonymization'])
    test_df = test_df.rename(columns={'Original': 'text'})
    
    test_texts = test_df['text'].tolist()
    print(f"Loaded {len(test_texts)} samples from the test dataset.")

    # --- 2. Benchmark Original PyTorch Model ---
    print("\nBenchmarking original PyTorch model (on CPU)...")
    pytorch_model = DistilBertForSequenceClassification.from_pretrained("./fine_tuned_model_optimized")
    pytorch_model.to("cpu").eval()  # Ensure model is on CPU and in eval mode

    pytorch_start_time = time.time()
    with torch.no_grad():
        for text in tqdm(test_texts, desc="PyTorch Inference"):
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            _ = pytorch_model(**inputs)
    pytorch_end_time = time.time()
    
    pytorch_total_time = pytorch_end_time - pytorch_start_time
    pytorch_avg_time = pytorch_total_time / len(test_texts)

    # --- 3. Benchmark ONNX Model ---
    print("\nBenchmarking ONNX model...")
    onnx_session = ort.InferenceSession("./onnx_model/model.onnx")

    onnx_start_time = time.time()
    for text in tqdm(test_texts, desc="ONNX Inference"):
        inputs = tokenizer(text, return_tensors="np", truncation=True, padding=True)
        input_feed = {'input_ids': inputs['input_ids'], 'attention_mask': inputs['attention_mask']}
        _ = onnx_session.run(None, input_feed)
    onnx_end_time = time.time()

    onnx_total_time = onnx_end_time - onnx_start_time
    onnx_avg_time = onnx_total_time / len(test_texts)

    # --- 4. Print Results ---
    speedup_factor = pytorch_avg_time / onnx_avg_time

    print("\n--- Inference Speed Benchmark Results ---")
    print(f"Dataset size: {len(test_texts)} samples")
    print("\nOriginal PyTorch Model:")
    print(f"  - Total time: {pytorch_total_time:.4f} seconds")
    print(f"  - Average time per sample: {pytorch_avg_time * 1000:.4f} ms")
    
    print("\nONNX Model:")
    print(f"  - Total time: {onnx_total_time:.4f} seconds")
    print(f"  - Average time per sample: {onnx_avg_time * 1000:.4f} ms")

    print("\n--- Summary ---")
    print(f"The ONNX model is {speedup_factor:.2f}x faster than the original PyTorch model.")
    print("-----------------------------------------")

if __name__ == "__main__":
    benchmark_models()

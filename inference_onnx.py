
import onnxruntime as ort
from transformers import DistilBertTokenizer
import numpy as np

def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)

def run_onnx_inference():
    """
    Runs inference using the ONNX model.
    """
    model_dir = "./fine_tuned_model_optimized"
    onnx_model_path = "./onnx_model/model.onnx"
    
    # Load the tokenizer
    tokenizer = DistilBertTokenizer.from_pretrained(model_dir)

    # Create an ONNX inference session
    session = ort.InferenceSession(onnx_model_path)

    # Sample text for inference
    text = "This is a sample text to check the model."

    # Tokenize the input text
    inputs = tokenizer(text, return_tensors="np", padding="max_length", truncation=True, max_length=512)
    
    input_feed = {
        'input_ids': inputs['input_ids'],
        'attention_mask': inputs['attention_mask']
    }

    # Run inference
    outputs = session.run(None, input_feed)
    
    # The output is logits, apply softmax to get probabilities
    logits = outputs[0]
    probabilities = softmax(logits)
    
    prediction = np.argmax(probabilities, axis=1)[0]
    
    labels = ['Does Not Need Anonymization', 'Needs Anonymization']
    
    print(f"Text: '{text}'")
    print(f"Prediction: {labels[prediction]}")
    print(f"Probabilities: {probabilities}")

if __name__ == "__main__":
    run_onnx_inference()

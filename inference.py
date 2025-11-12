import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

def predict_anonymization(text):
    
    model = DistilBertForSequenceClassification.from_pretrained("./fine_tuned_model")
    tokenizer = DistilBertTokenizer.from_pretrained("./fine_tuned_model")

    
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    
    with torch.no_grad():
        outputs = model(**inputs)

    
    logits = outputs.logits
    prediction_index = torch.argmax(logits, dim=1).item()

    
    label = "Needs Anonymization" if prediction_index == 1 else "Does Not Need Anonymization"

    return label, prediction_index, logits

if __name__ == "__main__":
    
    sample_text = "King siril is a good king"
    label, index, logits = predict_anonymization(sample_text)
    print(f"The text: '{sample_text}'")
    print(f"Raw Logits: {logits}")
    print(f"Predicted Index: {index}")
    print(f"Prediction: {label}")
    print("-" * 20)


    sample_text_2 = "This is a general statement about the weather."
    label_2, index_2, logits_2 = predict_anonymization(sample_text_2)
    print(f"The text: '{sample_text_2}'")
    print(f"Raw Logits: {logits_2}")
    print(f"Predicted Index: {index_2}")
    print(f"Prediction: {label_2}")

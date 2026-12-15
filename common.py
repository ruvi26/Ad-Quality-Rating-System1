
import re
import json
import pickle
from pathlib import Path
from datetime import datetime

import streamlit as st
import torch
import torch.nn as nn
from transformers import DistilBertTokenizerFast, DistilBertModel



# Model definitions / loading

class DistilBertWithStructuredFeatures(nn.Module):
    def __init__(self, n_structured_features=3, dropout=0.3):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        bert_hidden_size = self.bert.config.hidden_size
        combined_size = bert_hidden_size + n_structured_features
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(combined_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def forward(self, input_ids, attention_mask, structured):
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = bert_output.last_hidden_state[:, 0, :]
        combined = torch.cat([cls_embedding, structured], dim=1)
        return self.classifier(combined)


@st.cache_resource(show_spinner="Loading models (first run only, ~30-60s)...")
def load_models():
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("logistic_regression_model.pkl", "rb") as f:
        clf = pickle.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bert_model = DistilBertWithStructuredFeatures(n_structured_features=3).to(device)
    bert_model.load_state_dict(
        torch.load("distilbert_structured_model.pt", map_location=device)
    )
    bert_model.eval()
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    return vectorizer, clf, bert_model, tokenizer, device



HISTORY_FILE = Path("scan_history.json")


def load_history_from_disk():
    if not HISTORY_FILE.exists():
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for entry in raw:
            if entry.get("timestamp"):
                entry["timestamp"] = datetime.fromisoformat(entry["timestamp"])
            entry.setdefault("id", f"{entry['timestamp'].timestamp():.6f}" if entry.get("timestamp") else str(id(entry)))
            entry.setdefault("tfidf_pred", "n/a")
            entry.setdefault("bert_pred", "n/a")
            entry.setdefault("review_status", "Model-only")
            entry.setdefault("review_note", "")
        return raw
    except (json.JSONDecodeError, ValueError, KeyError):
        return []


def save_history_to_disk(history):
    serializable = []
    for entry in history:
        entry_copy = dict(entry)
        if isinstance(entry_copy.get("timestamp"), datetime):
            entry_copy["timestamp"] = entry_copy["timestamp"].isoformat()
        serializable.append(entry_copy)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


FRAUD_LANGUAGE_SIGNALS = [
    "link", "earn", "money", "cash", "data entry", "clerk", "phone",
    "email", "receptionist", "work home", "aptitude", "administrative",
]



def get_risk_tier(score):
    if score < 35:
        return "Low Risk", "#2e7d32", "This posting shows few indicators associated with fraudulent listings."
    elif score < 65:
        return "Caution", "#f9a825", "This posting shows some indicators worth reviewing carefully before proceeding."
    else:
        return "High Risk", "#c62828", "This posting shows multiple indicators strongly associated with fraudulent listings. Exercise significant caution."


def build_flags(text_raw, telecommuting, has_company_logo, has_questions, has_profile, has_benefits):
    structural_flags = []
    structural_flags.append(("Company logo present", "ok") if has_company_logo else ("No company logo provided", "warning"))
    structural_flags.append(("Screening questions present", "ok") if has_questions else ("No screening questions included", "warning"))
    structural_flags.append(("Company profile present", "ok") if has_profile else ("No company profile provided", "warning"))
    structural_flags.append(("Benefits information present", "ok") if has_benefits else ("No benefits information listed", "warning"))

    text_lower = text_raw.lower()
    language_flags = []
    found_terms = [term for term in FRAUD_LANGUAGE_SIGNALS if term in text_lower]
    if found_terms:
        for term in found_terms:
            language_flags.append((f'Contains term associated with fraud patterns: "{term}"', "warning"))
    else:
        language_flags.append(("No known high-risk language terms detected", "ok"))

    return structural_flags, language_flags


def predict(title, description, requirements, benefits, company_profile,
            telecommuting, has_company_logo, has_questions,
            vectorizer, clf, bert_model, tokenizer, device):
    full_text = f"{title} {company_profile} {description} {requirements} {benefits}"
    text = clean_text(full_text)

    tfidf_vec = vectorizer.transform([text])
    tfidf_pred = clf.predict(tfidf_vec)[0]
    tfidf_prob = clf.predict_proba(tfidf_vec)[0][1]

    encoding = tokenizer(
        text, truncation=True, padding="max_length", max_length=256, return_tensors="pt"
    )
    structured = torch.tensor(
        [[telecommuting, has_company_logo, has_questions]], dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        logits = bert_model(
            encoding["input_ids"].to(device),
            encoding["attention_mask"].to(device),
            structured,
        )
        probs = torch.softmax(logits, dim=1)
        bert_pred = torch.argmax(probs, dim=1).item()
        bert_prob = probs[0][1].item()

    return {
        "tfidf_pred": "Fraudulent" if tfidf_pred == 1 else "Genuine",
        "tfidf_prob": tfidf_prob,
        "bert_pred": "Fraudulent" if bert_pred == 1 else "Genuine",
        "bert_prob": bert_prob,
    }


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)

CSV_PATH = "cleaned_jobs.csv"

df = pd.read_csv(CSV_PATH)

X_text = df["clean_text"]
y = df["fraudulent"]


X_train, X_test, y_train, y_test = train_test_split(
    X_text, y, test_size=0.2, random_state=42, stratify=y
)


vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 2),   
    stop_words="english",
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


clf = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
)
clf.fit(X_train_vec, y_train)

y_pred = clf.predict(X_test_vec)

print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_test, y_pred, target_names=["genuine", "fraudulent"]))

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)
print(confusion_matrix(y_test, y_pred))

print("\nF1 (fraudulent class):", f1_score(y_test, y_pred, pos_label=1))


feature_names = vectorizer.get_feature_names_out()
coefs = clf.coef_[0]
top_fraud_idx = coefs.argsort()[-20:][::-1]
print("\nTop 20 words/phrases pushing toward 'fraudulent':")
for i in top_fraud_idx:
    print(f"  {feature_names[i]:30s}  weight={coefs[i]:.3f}")

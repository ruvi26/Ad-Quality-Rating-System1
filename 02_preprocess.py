
import re
import pandas as pd

CSV_PATH = "fake_job_postings.csv"
OUTPUT_PATH = "cleaned_jobs.csv"

df = pd.read_csv(CSV_PATH)



text_cols = ["title", "company_profile", "description", "requirements", "benefits"]
for col in text_cols:
    df[col] = df[col].fillna("")


df["full_text"] = (
    df["title"] + " "
    + df["company_profile"] + " "
    + df["description"] + " "
    + df["requirements"] + " "
    + df["benefits"]
)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)       
    text = re.sub(r"http\S+|www\.\S+", " ", text)  
    text = re.sub(r"[^a-z\s]", " ", text)      
    text = re.sub(r"\s+", " ", text).strip()   
    return text


df["clean_text"] = df["full_text"].apply(clean_text)


before = len(df)
df = df[df["clean_text"].str.len() > 0]
print(f"Dropped {before - len(df)} rows with no usable text.")


keep_cols = [
    "clean_text",
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "fraudulent",
]
df_final = df[keep_cols].copy()

df_final.to_csv(OUTPUT_PATH, index=False)
print(f"Saved cleaned data to {OUTPUT_PATH} — shape: {df_final.shape}")

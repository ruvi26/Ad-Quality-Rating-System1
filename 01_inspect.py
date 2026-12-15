
import pandas as pd

CSV_PATH = "fake_job_postings.csv"

df = pd.read_csv(CSV_PATH)

print("=" * 60)
print("SHAPE:", df.shape)
print("=" * 60)

print("\nCOLUMNS AND DTYPES:")
print(df.dtypes)

print("\n" + "=" * 60)
print("CLASS BALANCE (fraudulent column):")
print(df["fraudulent"].value_counts())
print(df["fraudulent"].value_counts(normalize=True) * 100, "%")

print("\n" + "=" * 60)
print("MISSING VALUES PER COLUMN:")
print(df.isnull().sum().sort_values(ascending=False))

print("\n" + "=" * 60)
print("SAMPLE FRAUDULENT POSTING:")
print(df[df["fraudulent"] == 1][["title", "description"]].iloc[0])

print("\n" + "=" * 60)
print("SAMPLE GENUINE POSTING:")
print(df[df["fraudulent"] == 0][["title", "description"]].iloc[0])

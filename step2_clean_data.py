import pandas as pd

# Load dataset
df = pd.read_csv("data/indian movies.csv")

# Standardize column names
df.columns = [
    "id", "movie_name", "year", "duration",
    "rating", "votes", "genre", "language"
]

# Replace '-' with NaN
df.replace("-", pd.NA, inplace=True)

# Convert rating to numeric
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

# Clean votes (remove commas) and convert to numeric
df["votes"] = (
    df["votes"]
    .astype(str)
    .str.replace(",", "", regex=True)
)
df["votes"] = pd.to_numeric(df["votes"], errors="coerce")

# Drop rows without rating (movie success target)
df_clean = df.dropna(subset=["rating"])

# Fill missing genres and language
df_clean["genre"] = df_clean["genre"].fillna("Unknown")
df_clean["language"] = df_clean["language"].fillna("Unknown")

# Save cleaned data
df_clean.to_csv("data/indian movies cleaned.csv", index=False)

print("✅ Data Cleaning Completed")
print("Original shape:", df.shape)
print("Cleaned shape:", df_clean.shape)
print("Cleaned data saved to 'data/indian movies cleaned.csv'")
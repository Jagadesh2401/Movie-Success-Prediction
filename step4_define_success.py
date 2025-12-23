import pandas as pd

df = pd.read_csv("data/indian movies cleaned.csv")

df["success"] = df["rating"].apply(lambda x: 1 if x >= 7 else 0)

df.to_csv("data/indian movies model ready.csv", index=False)

print(df["success"].value_counts())

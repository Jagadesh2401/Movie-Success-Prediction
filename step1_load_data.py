import pandas as pd

df = pd.read_csv("data/indian movies.csv")

print("Rows & Columns:", df.shape)
print("\nColumns:")
print(df.columns)
print("\nSample rows:")
print(df.head())
print(df.shape)

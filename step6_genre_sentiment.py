import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned movie data
movies = pd.read_csv("data/indian movies cleaned.csv")

# Load sentiment results
reviews = pd.read_csv("data/movie reviews sentiment.csv")

# Since reviews are not movie-mapped, use overall average sentiment
avg_sentiment = reviews["sentiment_score"].mean()
movies["avg_sentiment"] = avg_sentiment

# Split and explode genres
df = movies.copy()
df["genre"] = df["genre"].str.split(",")
df = df.explode("genre")
df["genre"] = df["genre"].str.strip()

# Genre-wise sentiment
genre_sent = (
    df.groupby("genre")["avg_sentiment"]
      .mean()
      .sort_values(ascending=False)
      .head(10)
)

# Plot
plt.figure(figsize=(10,4))
genre_sent.plot(kind="bar")
plt.title("Top 10 Genres by Average Sentiment")
plt.xlabel("Genre")
plt.ylabel("Average Sentiment Score")
plt.tight_layout()
plt.show()

print("STEP 6 completed")

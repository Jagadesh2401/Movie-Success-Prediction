import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns

# Download VADER lexicon (run once)
nltk.download("vader_lexicon")

# Load Reviews Dataset

reviews = pd.read_csv("data/movie reviews.csv")

print("Dataset Shape:", reviews.shape)
print(reviews.head())

# Initialize VADER

sia = SentimentIntensityAnalyzer()

# Calculate Sentiment Score

reviews["sentiment_score"] = reviews["review"].astype(str).apply(
    lambda x: sia.polarity_scores(x)["compound"]
)

# Label Sentiment

def get_sentiment(score):
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

reviews["sentiment"] = reviews["sentiment_score"].apply(get_sentiment)

# Save Output

reviews.to_csv("data/movie reviews sentiment.csv", index=False)

print("Sentiment analysis completed")
print(reviews["sentiment"].value_counts())

# Visualization: Sentiment Distribution

plt.figure(figsize=(6,4))
sns.countplot(x="sentiment", data=reviews)
plt.title("Audience Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.show()

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load model-ready movie data
df = pd.read_csv("data/indian movies cleaned.csv")

# Create success target
df["success"] = df["rating"].apply(lambda x: 1 if x >= 7 else 0)

# Add average sentiment (from reviews)
reviews = pd.read_csv("data/movie reviews sentiment.csv")
df["avg_sentiment"] = reviews["sentiment_score"].mean()

# Prepare features
X = df[["votes", "avg_sentiment"]].fillna(0)
y = df["success"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model (interpretable & interview-friendly)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("STEP 7 Model training and evaluation completed")
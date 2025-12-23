import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns 

df = pd.read_csv("data/indian movies cleaned.csv")

# 1 IMDb Rating Distribution

plt.figure(figsize=(8,4))
sns.histplot(df["rating"], bins=20, kde=True)
plt.title("Distribution of IMDb Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of Movies")
plt.show()


# 2 Top 10 Languages by Movie Count

plt.figure(figsize=(10,4))
df["language"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Languages by Number of Movies")
plt.xlabel("Language")
plt.ylabel("Movie Count")
plt.show()

# 3 Average Rating by Language

plt.figure(figsize=(10,4))
df.groupby("language")["rating"].mean().sort_values(ascending=False).head(10).plot(kind="bar")
plt.title("Top 10 Languages by Average IMDb Rating")
plt.xlabel("Language")
plt.ylabel("Average Rating")
plt.show()

# 4 Rating Distribution by Language (Boxplot)

top_languages = df["language"].value_counts().head(5).index
df_top_langs = df[df["language"].isin(top_languages)]

plt.figure(figsize=(10,5))
sns.boxplot(x="language", y="rating", data=df_top_langs)
plt.title("IMDb Rating Distribution by Language")
plt.xlabel("Language")
plt.ylabel("Rating")
plt.show()


# 5 Genre-wise Average Rating

df_genre = df.copy()
df_genre["genre"] = df_genre["genre"].str.split(",")
df_genre = df_genre.explode("genre")
df_genre["genre"] = df_genre["genre"].str.strip()

plt.figure(figsize=(10,4))
df_genre.groupby("genre")["rating"].mean().sort_values(ascending=False).head(10).plot(kind="bar")
plt.title("Top 10 Genres by Average IMDb Rating")
plt.xlabel("Genre")
plt.ylabel("Average Rating")
plt.show()

# 6 Votes vs Rating (Popularity vs Quality)

plt.figure(figsize=(8,5))
sns.scatterplot(x="votes", y="rating", data=df, alpha=0.5)
plt.xscale("log")
plt.title("Votes vs IMDb Rating")
plt.xlabel("Votes (log scale)")
plt.ylabel("Rating")
plt.show()

# 7 Movie Success vs Failure

df["success"] = df["rating"].apply(lambda x: 1 if x >= 7 else 0)

plt.figure(figsize=(5,4))
sns.countplot(x="success", data=df)
plt.title("Movie Success vs Failure")
plt.xlabel("Success (1 = Hit, 0 = Not Hit)")
plt.ylabel("Count")
plt.show()

# 8 Language-wise Success Rate

plt.figure(figsize=(10,4))
df.groupby("language")["success"].mean().sort_values(ascending=False).head(10).plot(kind="bar")
plt.title("Top 10 Languages by Movie Success Rate")
plt.xlabel("Language")
plt.ylabel("Success Rate")
plt.show()

# 9 Rating Trend Over Years

plt.figure(figsize=(10,4))
sns.lineplot(x="year", y="rating", data=df)
plt.title("IMDb Rating Trend Over Years")
plt.xlabel("Year")
plt.ylabel("Average Rating")
plt.show()

# 10 Top 10 Highest Rated Movies

top_movies = df.sort_values("rating", ascending=False).head(10)

plt.figure(figsize=(8,4))
sns.barplot(x="rating", y="movie_name", data=top_movies)
plt.title("Top 10 Highest Rated Indian Movies")
plt.xlabel("Rating")
plt.ylabel("Movie Name")
plt.show()

print("EDA completed successfully!")

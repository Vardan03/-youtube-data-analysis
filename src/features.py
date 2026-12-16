"""Clean the raw data, add sentiment and TF-IDF, save data/processed/videos.csv.

Usage (from the project root):
    python -m src.features
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "videos.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "videos.csv"

N_TFIDF_TERMS = 30

# Known when a video is published. Likes and comments are left out on purpose:
# they accumulate together with views, so they would leak the answer.
BASE_FEATURES = [
    "log_duration", "age_days", "publish_hour", "is_weekend",
    "title_length", "n_tags", "title_sentiment", "description_sentiment",
]


def clean_text(text):
    text = re.sub(r"https?://\S+|www\.\S+", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()


def prepare(raw):
    df = raw.drop_duplicates("video_id").copy()
    for column in ["title", "description", "tags"]:
        df[column] = df[column].fillna("")
    for column in ["views", "likes", "comments"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True)
    df["duration_sec"] = pd.to_timedelta(df["duration"], errors="coerce").dt.total_seconds()

    # Live or upcoming streams have no views or no duration yet.
    df = df[(df["views"] > 0) & (df["duration_sec"] > 0)].copy()

    df["title_clean"] = df["title"].map(clean_text)
    df["description_clean"] = df["description"].map(clean_text)
    df["log_views"] = np.log1p(df["views"])
    df["log_duration"] = np.log1p(df["duration_sec"])
    df["age_days"] = (df["fetched_at"] - df["published_at"]).dt.total_seconds() / 86400
    df["publish_hour"] = df["published_at"].dt.hour  # UTC
    df["is_weekend"] = (df["published_at"].dt.day_of_week >= 5).astype(int)
    df["title_length"] = df["title_clean"].str.len()
    df["n_tags"] = df["tags"].map(lambda tags: len(tags.split("|")) if tags else 0)
    return df.reset_index(drop=True)


def add_sentiment(df):
    """VADER compound score from -1 to 1. It only understands English text."""
    analyzer = SentimentIntensityAnalyzer()
    for column in ["title", "description"]:
        df[f"{column}_sentiment"] = df[f"{column}_clean"].map(
            lambda text: analyzer.polarity_scores(text)["compound"]
        )
    return df


def add_tfidf(df, n_terms=N_TFIDF_TERMS):
    """Add one tfidf_<term> column for each of the most frequent terms."""
    vectorizer = TfidfVectorizer(stop_words="english", max_features=n_terms, min_df=2,
                                 token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
    matrix = vectorizer.fit_transform(df["title_clean"] + " " + df["description_clean"])
    columns = [f"tfidf_{term}" for term in vectorizer.get_feature_names_out()]
    return pd.concat([df, pd.DataFrame(matrix.toarray(), columns=columns, index=df.index)], axis=1)


def feature_columns(df):
    return BASE_FEATURES + [c for c in df.columns if c.startswith("tfidf_")]


def main():
    raw = pd.read_csv(RAW_PATH)
    df = add_tfidf(add_sentiment(prepare(raw)))
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False, encoding="utf-8")
    print(f"Kept {len(df)} of {len(raw)} videos, {df.shape[1]} columns: {PROCESSED_PATH}")


if __name__ == "__main__":
    main()

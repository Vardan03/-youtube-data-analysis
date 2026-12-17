"""Clean the raw data, add features, sentiment and TF-IDF, save data/processed/videos.csv.

Usage (from the project root):
    python -m src.features
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "videos.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "videos.csv"

N_TFIDF_TERMS = 30

# Known when a video is published. Likes and comments are left out on purpose:
# they accumulate together with views, so they would leak the answer.
BASE_FEATURES = [
    "is_short", "log_duration", "age_years", "is_weekend",  # format and timing
    "is_compilation", "is_australia", "is_dragons_den",  # content type (reference: US pitch)
    "title_length", "caps_words", "has_exclamation", "has_question", "has_drama",  # presentation
    "names_kevin", "names_mark", "names_barbara", "names_other_shark",  # sharks
    "title_sentiment", "description_sentiment",
]
# Only known for videos about a single pitch, so they are analysed on that subset.
PITCH_FEATURES = ["log_ask_usd", "equity_pct"]

SHOW_NAME = (r"@?shark\s*tank\s*(?:global|australia|aus?|usa?|brasil|canada)\b"
             r"|dragons?['’]?\s*den\s*(?:canada|ca|uk|irl|ireland)?\b")
COMPILATION = (r"\btop\s+\d+|\b(?:best|worst)\b.*\b(?:month|season|moments|pitches|bits)\b|\bmoments\b"
               r"|\bpitches\b|\bmost\b.*\b(?:products|entrepreneurs|investments|rejections|offers|deals)\b"
               r"|\bbiggest\b.*\b(?:deals|investments|fights)\b|\bcompilation\b|\bmarathon\b")
DRAMA = (r"\b(?:fights?|fighting|war|wars|battles?|brutal|savage|ruthless|worst|hates?|angry|furious|rude"
         r"|insult\w*|roasts?|explosive|intense|heated|argu\w+|shock\w*|crazy|craziest|insane|disaster"
         r"|destroy\w*|slams?|rips?|calls? out|lies|liar|lying|scam|cry|cries|crying|tears)\b")
SHARKS = {
    "names_kevin": r"\bkevin\b(?!\s+hart)|o['’]leary|mr\.?\s*wonderful",
    "names_mark": r"\bmark\b|\bcuban\b",
    "names_barbara": r"\bbarbara\b",
    "names_other_shark": r"\b(?:lori|robert|daymond)\b",
}

# Product categories, matched in the title and the description. The first match wins.
CATEGORIES = {
    "food & drink": r"food|snacks?|drinks?|beverages?|coffee|tea|sauces?|cakes?|cook\w*|chocolate|candy|wine|beer"
                    r"|pizza|bbq|meat|chicken|restaurants?|bak\w+|ice cream|protein|vegan|soda|water bottle|cocktails?"
                    r"|alcohol\w*|popcorn|butter|cheese|bread|fruit|kitchen|meals?|eat\w*|whisk\w*|vodka|burgers?",
    "kids & baby": r"kids?|bab(?:y|ies)|child\w*|toys?|parents?|moms?|toddlers?|infants?|diapers?|nursery",
    "pets": r"pets?|dogs?|cats?|pupp\w+|horses?|fish\w*",
    "beauty & fashion": r"beauty|hair\w*|skin\w*|makeup|cosmetics?|cloth\w+|fashion|shoes?|sneakers?|socks?|dress\w*"
                        r"|jewel\w+|lash\w*|nails?|bras?|underwear|apparel|shirts?|swimwear|beard|shav\w+|perfume|bags?",
    "health & fitness": r"fitness|gym|workout|exercise|health\w*|yoga|sports?|medical|sleep\w*|pain|wellness"
                        r"|golf|bik\w+|swim\w*|ball|surf\w*|ski\w*|toilet\w*|hygiene|teeth|tooth\w*",
    "tech & apps": r"apps?|tech\w*|software|online|platform|website|digital|robots?|smart|phones?|electric|gaming|ai|3d",
    "home & outdoor": r"home|house\w*|clean\w*|furniture|garden\w*|bed|bedding|camp\w*|tools?|cars?|lights?|travel",
}

STOP_WORDS = list(ENGLISH_STOP_WORDS | set(
    "shark sharks tank dragon dragons den seeking stake equity ask asking business company entrepreneur "
    "entrepreneurs episode season pitch pitches product products watch shorts don ve ll "
    "global return mr entered based owner founder pitching exchange "
    "kevin wonderful leary mark cuban barbara corcoran lori robert daymond".split()))  # sharks have own columns


def clean_text(text):
    text = re.sub(r"https?://\S+|www\.\S+|#\w+", " ", str(text))
    return re.sub(r"\s+", " ", text).strip(" |-")


def clean_title(title):
    return clean_text(re.sub(SHOW_NAME, " ", title, flags=re.I).replace("|", " "))


def clean_descriptions(df, max_share=0.01):
    """Keep only the lines written for the video.

    The channel repeats the same links and "About Shark Tank" text under almost every
    video, so a line used in more than `max_share` of videos is dropped, and so is
    a copy of the title.
    """
    lines = df["description"].str.split("\n").map(lambda xs: [clean_text(x) for x in xs])
    counts = lines.map(set).explode().value_counts()
    boilerplate = set(counts[counts > max(2, max_share * len(df))].index)
    junk = re.compile(r"^(?:watch|subscribe|follow|about shark|some of the links|from season)\b"
                      r"|facebook|instagram|twitter|tiktok", re.I)
    return pd.Series(
        [" ".join(x for x in xs if x and x not in boilerplate and not junk.search(x)
                  and clean_title(x).lower() != clean_title(title).lower())
         for xs, title in zip(lines, df["title"])],
        index=df.index,
    )


def parse_ask(text):
    """'seeking $100,000 for 5%' -> (100000, 5). Returns NaN when there is no such phrase."""
    match = re.search(
        r"([$£€])\s?(\d[\d,]*(?:\.\d+)?)\s?(k|m|mil|million|thousand)?\b[^$£€%]{0,60}?(\d+(?:\.\d+)?)\s?%",
        text, flags=re.I)
    if not match:
        return pd.Series({"ask": np.nan, "currency": None, "equity_pct": np.nan})
    currency, amount, unit, equity = match.groups()
    factor = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mil": 1e6, "million": 1e6}.get((unit or "").lower(), 1)
    return pd.Series({"ask": float(amount.replace(",", "")) * factor, "currency": currency,
                      "equity_pct": float(equity)})


def has(series, pattern):
    return series.str.contains(pattern, case=False, regex=True).astype(int)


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
    df = df[(df["views"] > 0) & (df["duration_sec"] > 0)].reset_index(drop=True)

    df["title_clean"] = df["title"].map(clean_title)
    df["description_clean"] = clean_descriptions(df)
    df["log_views"] = np.log1p(df["views"])
    df["log_duration"] = np.log1p(df["duration_sec"])
    df["age_years"] = (df["fetched_at"] - df["published_at"]).dt.total_seconds() / (365.25 * 86400)
    df["is_weekend"] = (df["published_at"].dt.day_of_week >= 5).astype(int)
    df["is_short"] = ((df["duration_sec"] <= 60) | df["title"].str.contains("#shorts", case=False)).astype(int)
    return df


def add_content_features(df):
    title = df["title_clean"]
    df["is_compilation"] = has(title, COMPILATION)
    df["is_dragons_den"] = has(df["title"], r"dragons?['’]?\s*den")
    df["is_australia"] = (has(df["title"], r"\baus?\b|australia") & (1 - df["is_dragons_den"]))
    df["title_length"] = title.str.len()
    # Words in capitals, ignoring one- and two-letter ones such as "I" or "US".
    df["caps_words"] = title.str.count(r"\b[A-Z]{3,}\b")
    df["has_exclamation"] = has(title, "!")
    df["has_question"] = has(title, r"\?")
    df["has_drama"] = has(title, DRAMA)
    for column, pattern in SHARKS.items():
        df[column] = has(title, pattern)

    df = pd.concat([df, df["description_clean"].map(parse_ask).apply(pd.Series)], axis=1)
    # Compilations have no single ask; amounts under 1,000 are typos such as "$175" for "$175k".
    df.loc[(df["is_compilation"] == 1) | (df["ask"] < 1000), ["ask", "currency", "equity_pct"]] = np.nan
    # Australian dollars also use "$", so only US pitches are comparable in USD.
    is_us = (df["is_australia"] == 0) & (df["is_dragons_den"] == 0) & (df["currency"] == "$")
    df["log_ask_usd"] = np.log(df["ask"].where(is_us))
    df["valuation"] = df["ask"] / (df["equity_pct"].where(df["equity_pct"] > 0) / 100)

    text = title + " " + df["description_clean"]
    df["category"] = "other"
    for name, pattern in reversed(CATEGORIES.items()):  # reversed: the first category wins
        df.loc[text.str.contains(rf"\b(?:{pattern})\b", case=False, regex=True), "category"] = name
    df.loc[df["is_compilation"] == 1, "category"] = "compilation"
    return df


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
    vectorizer = TfidfVectorizer(stop_words=STOP_WORDS, max_features=n_terms, min_df=2,
                                 token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
    matrix = vectorizer.fit_transform(df["title_clean"] + " " + df["description_clean"])
    columns = [f"tfidf_{term}" for term in vectorizer.get_feature_names_out()]
    return pd.concat([df, pd.DataFrame(matrix.toarray(), columns=columns, index=df.index)], axis=1)


def feature_columns(df):
    return BASE_FEATURES + [c for c in df.columns if c.startswith("tfidf_")]


def main():
    raw = pd.read_csv(RAW_PATH)
    df = add_tfidf(add_sentiment(add_content_features(prepare(raw))))
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False, encoding="utf-8")
    print(f"Kept {len(df)} of {len(raw)} videos, {df.shape[1]} columns: {PROCESSED_PATH}")


if __name__ == "__main__":
    main()

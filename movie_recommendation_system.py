"""
Movie Recommendation System
Recommend movies using content-based filtering with Pandas.
"""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd


def build_movie_dataset() -> pd.DataFrame:
    """Create a small movie dataset with content features."""
    data = [
        {
            "title": "Inception",
            "genres": "Sci-Fi Thriller Action",
            "keywords": "dream mind-bending heist subconscious",
            "rating": 8.8,
        },
        {
            "title": "Interstellar",
            "genres": "Sci-Fi Drama Adventure",
            "keywords": "space time black-hole survival emotion",
            "rating": 8.7,
        },
        {
            "title": "The Dark Knight",
            "genres": "Action Crime Drama",
            "keywords": "hero villain gotham detective",
            "rating": 9.0,
        },
        {
            "title": "The Matrix",
            "genres": "Sci-Fi Action",
            "keywords": "virtual-reality rebellion simulation cyberpunk",
            "rating": 8.7,
        },
        {
            "title": "La La Land",
            "genres": "Romance Drama Musical",
            "keywords": "love music dream career",
            "rating": 8.0,
        },
        {
            "title": "Titanic",
            "genres": "Romance Drama",
            "keywords": "love tragedy ship historical",
            "rating": 7.9,
        },
        {
            "title": "The Conjuring",
            "genres": "Horror Mystery Thriller",
            "keywords": "ghost haunted paranormal fear",
            "rating": 7.5,
        },
        {
            "title": "Get Out",
            "genres": "Horror Thriller Mystery",
            "keywords": "psychological suspense social satire",
            "rating": 7.8,
        },
        {
            "title": "Toy Story",
            "genres": "Animation Family Comedy",
            "keywords": "toys friendship adventure fun",
            "rating": 8.3,
        },
        {
            "title": "Coco",
            "genres": "Animation Family Fantasy",
            "keywords": "music family afterlife colorful",
            "rating": 8.4,
        },
        {
            "title": "The Godfather",
            "genres": "Crime Drama",
            "keywords": "mafia family power classic",
            "rating": 9.2,
        },
        {
            "title": "Forrest Gump",
            "genres": "Drama Romance Comedy",
            "keywords": "life journey inspiration historical",
            "rating": 8.8,
        },
    ]
    return pd.DataFrame(data)


def normalize_tokens(text: str) -> list[str]:
    """Normalize text into lowercase tokens."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s\-]", " ", text.lower())
    return [token.replace("-", " ") for token in cleaned.split() if token.strip()]


def user_profile_tokens(user_interest: str) -> Counter:
    """Convert user interest string into a token counter."""
    tokens = normalize_tokens(user_interest)
    return Counter(tokens)


def movie_tokens(row: pd.Series) -> Counter:
    """Convert movie genres and keywords to a token counter."""
    content = f"{row['genres']} {row['keywords']}"
    tokens = normalize_tokens(content)
    return Counter(tokens)


def cosine_similarity(counter_a: Counter, counter_b: Counter) -> float:
    """Compute cosine similarity between two token counters."""
    if not counter_a or not counter_b:
        return 0.0

    shared_tokens = set(counter_a) & set(counter_b)
    dot_product = sum(counter_a[token] * counter_b[token] for token in shared_tokens)

    norm_a = sum(value * value for value in counter_a.values()) ** 0.5
    norm_b = sum(value * value for value in counter_b.values()) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def recommend_movies(
    df: pd.DataFrame, user_interest: str, top_n: int = 5
) -> pd.DataFrame:
    """Return top-N recommendations using content-based filtering."""
    interest_counter = user_profile_tokens(user_interest)
    if not interest_counter:
        raise ValueError("Please provide at least one valid interest keyword.")

    scored_df = df.copy()
    scored_df["similarity"] = scored_df.apply(
        lambda row: cosine_similarity(interest_counter, movie_tokens(row)), axis=1
    )

    # Sort by relevance first, then rating to break ties.
    recommendations = (
        scored_df.sort_values(by=["similarity", "rating"], ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return recommendations[["title", "genres", "rating", "similarity"]]


def main() -> None:
    print("=" * 50)
    print("Movie Recommendation System")
    print("=" * 50)
    print("Tell me what you like (genre, mood, keywords).")
    print("Example: sci-fi space thriller mind-bending\n")

    df = build_movie_dataset()

    while True:
        user_interest = input("Enter your interests: ").strip()
        try:
            results = recommend_movies(df, user_interest, top_n=5)
            print("\nTop Recommendations:")
            print("-" * 50)
            for index, row in results.iterrows():
                print(
                    f"{index + 1}. {row['title']} | {row['genres']} | "
                    f"Rating: {row['rating']:.1f} | Match: {row['similarity']:.2f}"
                )
        except ValueError as error:
            print(f"\n{error}")

        again = input("\nGet more recommendations? (yes/no): ").strip().lower()
        if again not in {"yes", "y"}:
            print("Enjoy your movie time!")
            break


if __name__ == "__main__":
    main()

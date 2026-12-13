import pandas as pd
from .loader import load_ratings


def main():
    ratings=load_ratings()
    validate_ratings(ratings)


def validate_ratings(ratings):
    """Check the raw ratings table; raise ValueError if anything is off."""
    df = ratings

    # Ensure there are no null values anywhere in the DataFrame

    if df.isna().any().any():
        raise ValueError("Null values found in ratings DataFrame!")

    # Ensure all ratings are between 1 and 5
    if not df["rating"].between(1, 5).all():
        raise ValueError("Ratings contain values outside the 1–5 range.")

    # Ensure there are no duplicate (user_id, movie_id) pairs
    if df.duplicated(subset=["user_id", "movie_id"]).any():
        raise ValueError("Duplicate (user_id, movie_id) pairs found.")

    # verify rows=1000209, users=6040, movies=3706
    if len(df) != 1000209 or df["user_id"].nunique() != 6040 or df["movie_id"].nunique() != 3706:
        raise ValueError(
                f" {len(df)} rows expected : 1000209 "
                f"{df['user_id'].nunique()} users expected : 6040, {df['movie_id'].nunique()} movies expected : 3706."
        )


if __name__ == "__main__":
    main()


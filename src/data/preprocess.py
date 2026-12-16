import pandas as pd
from .loader import load_ratings, load_movies, load_users
from pathlib import Path

current_file = Path(__file__).resolve()

root = current_file.parents[2]

processed_path = Path(root / "data" / "processed")

EXPECTED_ROWS = 1000209
EXPECTED_USERS = 6040
EXPECTED_MOVIES = 3706
EXPECTED_MOVIES_LISTED = 3883


def main():
    ratings = load_ratings()
    movies = load_movies()
    users = load_users()
    validate_ratings(ratings)
    validate_movies(movies)
    validate_users(users)

    ensure_relation_users_ratings(users, ratings)
    ensure_relation_movies_ratings(movies, ratings)
    reindexed_ratings, user_mapping, movies_mapping = reindex(ratings)
    train_set, test_set = temporal_split(reindexed_ratings)
    save_splits(train_set, test_set, user_mapping, movies_mapping)


def validate_movies(movies, expected_rows=EXPECTED_MOVIES_LISTED):
    """Check the raw movies table; raise ValueError if anything is off."""
    df = movies

    # Ensure there are no null values anywhere in the DataFrame
    if df.isna().any().any():
        raise ValueError("Null values found in movies DataFrame!")

    # verify rows=3883
    if len(df) != expected_rows:
        raise ValueError(f" {len(df)} rows expected : {expected_rows} ")
    # Ensure there are no duplicate movie_id values
    if df["movie_id"].duplicated().any():
        raise ValueError("Duplicate movie_id values found in movies table.")


def validate_users(users, expected_rows=EXPECTED_USERS):
    """Check the raw users table; raise ValueError if anything is off."""
    df = users

    # Ensure there are no null values anywhere in the DataFrame
    if df.isna().any().any():
        raise ValueError("Null values found in users DataFrame!")

    # verify rows=6040
    if len(df) != expected_rows:
        raise ValueError(f" {len(df)} rows expected : {expected_rows} ")
    # Ensure there are no duplicate user_id values
    if df["user_id"].duplicated().any():
        raise ValueError(f"Duplicate user_id values found in users table.")


def validate_ratings(
    ratings,
    expected_rows=EXPECTED_ROWS,
    expected_users=EXPECTED_USERS,
    expected_movies=EXPECTED_MOVIES,
):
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
    if (
        len(df) != expected_rows
        or df["user_id"].nunique() != expected_users
        or df["movie_id"].nunique() != expected_movies
    ):
        raise ValueError(
            f" {len(df)} rows expected : {expected_rows} "
            f"{df['user_id'].nunique()} users expected : {expected_users}, {df['movie_id'].nunique()} movies expected : {expected_movies}."
        )


def ensure_relation_users_ratings(users, ratings):
    """Ensure that all user_ids in ratings have same values in users table."""
    user_ids_ratings = ratings["user_id"].unique()
    user_ids_users = users["user_id"].unique()
    missing_ids = set(user_ids_ratings) - set(
        user_ids_users
    )  # checks for any missing values from the users table in ratings table (right to left)
    if missing_ids:
        raise ValueError(f"user_ids {missing_ids} in ratings not found in users table.")


def ensure_relation_movies_ratings(movies, ratings):
    """Ensure that all movie_ids in ratings have same values in movie table."""
    movie_ids_ratings = ratings["movie_id"].unique()
    movie_ids_movies = movies["movie_id"].unique()
    missing_ids = set(movie_ids_ratings) - set(
        movie_ids_movies
    )  # checks for any missing values from the movies table in ratings table (right to left)
    if missing_ids:
        raise ValueError(
            f"movie_ids {missing_ids} in ratings not found in movies table."
        )


def reindex(ratings):
    """Map user_id and movie_id to contiguous 0..n-1.

    Returns: the new ratings DataFrame, plus the original IDs so you can map back.
    """

    df = ratings.copy()
    codes, uniques = pd.factorize(
        df["user_id"], sort=True
    )  # sort the unique values to ensure consistent mapping across runs
    df["user_id"] = codes
    user_mapping = pd.DataFrame(
        {
            "new_user_id": range(len(uniques)),
            "original_user_id": uniques,
        }  # save the mapping of new_user_id to original_user_id in a dataframe (from unique:pd.index to dataframe)
    )
    codes, uniques = pd.factorize(df["movie_id"], sort=True)
    df["movie_id"] = codes
    movie_mapping = pd.DataFrame(
        {"new_movie_id": range(len(uniques)), "original_movie_id": uniques}
    )
    return df, user_mapping, movie_mapping


def temporal_split(ratings: pd.DataFrame, test_ratio=0.2):
    """Per user temporal : older go to train set and newer to test set."""

    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be strictly between 0 and 1.")

    ratings = ratings.copy()
    ratings_sorted = ratings.sort_values(
        by=["user_id", "timestamp", "movie_id"]
    )  # sort it by userid then timestamp and in case of a tie we use movie_id to break the tie (no randomness)
    ratings_sorted["position"] = ratings_sorted.groupby(
        "user_id"
    ).cumcount()  # indexing the position of each rating for each user
    ratings_sorted["count"] = ratings_sorted.groupby("user_id")["movie_id"].transform(
        "size"
    )  # count the number of ratings for each user

    split = (
        (ratings_sorted["count"] * (1 - test_ratio)).astype(int).clip(lower=1)
    )  # calc the split for each user(row) , split is {serie} , and make sure at least 1 in training set

    train_set = (
        ratings_sorted[ratings_sorted["position"] < split]
        .drop(columns=["position", "count"])
        .reset_index(drop=True)
    )
    test_set = (
        ratings_sorted[ratings_sorted["position"] >= split]
        .drop(columns=["position", "count"])
        .reset_index(drop=True)
    )

    return train_set, test_set


def save_splits(train, test, user_mapping, movie_mapping, out_dir=processed_path):
    """Save the train/test splits and the mapping to CSV files."""

    out_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    user_mapping.to_csv(out_dir / "user_mapping.csv", index=False)
    movie_mapping.to_csv(out_dir / "movie_mapping.csv", index=False)


if __name__ == "__main__":
    main()

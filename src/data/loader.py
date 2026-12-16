import pandas as pd
from pathlib import Path

current_path = Path(__file__).resolve()

root = current_path.parents[2]
path_to_data = root / "data" / "raw" / "ml-1m"


def load_movies(path_to=path_to_data):
    """Load the MovieLens 1M movies table.

    Args:
        path_to: Folder containing movies.dat (a Path or a string).

    Returns:
        DataFrame with columns movie_id, title, genres. The genres column
        is left as the raw string, e.g. "Animation|Children's|Comedy".
    """
    # MovieID::Title::Genres
    df = pd.read_csv(
        path_to / "movies.dat",
        sep="::",
        engine="python",
        names=["movie_id", "title", "genres"],
        encoding="latin-1",
    )

    return df


def load_ratings(path_to=path_to_data):
    """Load the MovieLens 1M ratings table.

    Args:
        path_to: Folder containing ratings.dat (a Path or a string).

    Returns:
        DataFrame with columns user_id, movie_id, rating, timestamp.
    """
    # UserID::MovieID::Rating::Timestamp
    df = pd.read_csv(
        path_to / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1",
    )
    return df


def load_users(path_to=path_to_data):
    """Load the MovieLens 1M users table.

    Args:
        path_to: Folder containing users.dat (a Path or a string).

    Returns:
        DataFrame with columns user_id, gender, age, occupation, zip_code.
        zip_code was made str so we don't lose any leading 0s e.g"0123"
    """
    # UserID::Gender::Age::Occupation::Zip-code
    df = pd.read_csv(
        path_to / "users.dat",
        sep="::",
        engine="python",
        names=["user_id", "gender", "age", "occupation", "zip_code"],
        encoding="latin-1",
        dtype={"zip_code": str},
    )
    return df

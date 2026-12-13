import pandas as pd
import pytest

from src.data.loader import load_ratings
from src.data.preprocess import validate_ratings


@pytest.fixture(scope="module")  # load ratings first
def ratings():
    """Real ratings, loaded once and shared by the tests in this file."""
    return load_ratings()


def test_valid_data_passes(ratings):
    validate_ratings(ratings)  # must not raise


def test_rating_out_of_range_fails(ratings):
    bad = ratings.copy()
    bad.loc[0, "rating"] = 7
    with pytest.raises(ValueError, match="1"):
        validate_ratings(bad)


def test_null_fails(ratings):
    bad = ratings.copy()
    bad.loc[0, "rating"] = None
    with pytest.raises(ValueError, match="Null"):
        validate_ratings(bad)


def test_duplicate_fails(ratings):
    bad = pd.concat([ratings, ratings.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_ratings(bad)

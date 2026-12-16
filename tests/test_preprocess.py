import pandas as pd
import pytest

from src.data.loader import load_ratings
from src.data.preprocess import (
    validate_ratings,
    validate_movies,
    validate_users,
    ensure_relation_users_ratings,
    ensure_relation_movies_ratings,
    reindex,
    temporal_split,
    save_splits,
)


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


def tiny_ratings():  # making a tiny ratings dataset for testing purposes
    """2 users x 10 ratings; non-contiguous ids so we can test reindex function."""
    n = 10
    return pd.DataFrame(
        {
            "user_id": [5] * n + [9] * n,
            "movie_id": list(range(10, 110, 10)) * 2,
            "rating": [3] * (2 * n),
            "timestamp": list(range(1, n + 1)) * 2,
        }
    )


def test_movies_duplicate_id_fails():
    movies = pd.DataFrame(
        {"movie_id": [1, 1, 2], "title": list("abc"), "genres": list("xyz")}
    )
    with pytest.raises(ValueError, match="Duplicate"):
        validate_movies(movies, expected_rows=3)


def test_users_wrong_row_count_fails():
    users = pd.DataFrame({"user_id": [1, 2], "gender": ["M", "F"]})
    with pytest.raises(ValueError, match="expected"):
        validate_users(users, expected_rows=3)


def test_unknown_user_in_ratings_fails():
    with pytest.raises(ValueError, match="not found"):
        ensure_relation_users_ratings(pd.DataFrame({"user_id": [5]}), tiny_ratings())


def test_unknown_movie_in_ratings_fails():
    with pytest.raises(ValueError, match="not found"):
        ensure_relation_movies_ratings(
            pd.DataFrame({"movie_id": [10, 20]}), tiny_ratings()
        )


def test_reindex_is_contiguous_and_reversible():
    original = tiny_ratings()
    new, user_map, movie_map = reindex(original)
    assert sorted(new.user_id.unique()) == [0, 1]
    assert sorted(new.movie_id.unique()) == list(range(10))
    back_u = new.user_id.map(user_map.set_index("new_user_id")["original_user_id"])
    back_m = new.movie_id.map(movie_map.set_index("new_movie_id")["original_movie_id"])
    assert back_u.tolist() == original.user_id.tolist()
    assert back_m.tolist() == original.movie_id.tolist()
    assert original.user_id.tolist()[0] == 5  # input not modified


def test_split_newest_20_percent_per_user_is_test():
    train, test = temporal_split(tiny_ratings())
    assert len(train) == 16 and len(test) == 4
    assert sorted(test.movie_id.unique()) == [90, 100]  # newest two of each user


def test_split_no_leakage_no_row_lost():
    train, test = temporal_split(tiny_ratings())
    assert len(train) + len(test) == 20
    assert set(train.user_id) == {5, 9}
    last_train = train.groupby("user_id").timestamp.max()
    first_test = test.groupby("user_id").timestamp.min()
    assert (last_train <= first_test).all()


def test_split_deterministic_with_tied_timestamps():
    df = tiny_ratings()
    df["timestamp"] = 1  # every rating tied
    a, _ = temporal_split(df)
    b, _ = temporal_split(df.sample(frac=1, random_state=0))  # shuffled input
    assert a.equals(b)


def test_split_bad_ratio_fails():
    with pytest.raises(ValueError):
        temporal_split(tiny_ratings(), test_ratio=1.5)


def test_save_splits_writes_files(tmp_path):
    new, um, mm = reindex(tiny_ratings())
    train, test = temporal_split(new)
    save_splits(train, test, um, mm, out_dir=tmp_path / "processed")
    for name in ["train", "test", "user_mapping", "movie_mapping"]:
        assert (tmp_path / "processed" / f"{name}.csv").exists()


def test_real_data_reindex_and_split(ratings):
    new, _, _ = reindex(ratings)
    assert new.user_id.max() + 1 == 6040 and new.movie_id.max() + 1 == 3706
    train, test = temporal_split(new)
    assert len(train) + len(test) == 1000209
    assert set(train.user_id) == set(range(6040))

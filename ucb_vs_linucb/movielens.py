"""MovieLens 1M as a logged bandit dataset.

The ``top_k`` most-rated movies are the arms. The context of a rating is the
rating user's profile, encoded as one-hot gender, age group and occupation
(2 + 7 + 21 = 30 binary features, exactly three of them set). The reward is 1
if the rating is at least 4 and 0 otherwise.

The dataset is not part of this repository. Download ``ml-1m.zip`` from
GroupLens and place ``ratings.dat`` and ``users.dat`` in ``data/``.
"""

from __future__ import annotations

import os

import pandas as pd

ARM_COLUMN = 'Arm'
REWARD_COLUMN = 'Reward'


def load_movielens(data_dir: str = 'data', top_k: int = 20) -> tuple[pd.DataFrame, list[str]]:
    """Load MovieLens 1M and turn it into a logged bandit dataset.

    Parameters
    ----------
    data_dir : str
        Directory that contains ``ratings.dat`` and ``users.dat``.
    top_k : int
        Number of most-rated movies to keep; these become arms ``0..top_k-1``
        in descending order of rating count.

    Returns
    -------
    df : DataFrame
        One row per rating of a top-``top_k`` movie, with columns ``Arm``,
        ``Reward`` and the user features.
    feature_cols : list of str
        Names of the context feature columns.
    """
    ratings_path = os.path.join(data_dir, 'ratings.dat')
    users_path = os.path.join(data_dir, 'users.dat')

    ratings_cols = ['UserID', 'MovieID', 'Rating', 'Timestamp']
    ratings = pd.read_csv(ratings_path, sep='::', names=ratings_cols, engine='python', encoding='latin-1')

    users_cols = ['UserID', 'Gender', 'Age', 'Occupation', 'Zip-code']
    users = pd.read_csv(users_path, sep='::', names=users_cols, engine='python', encoding='latin-1')

    top_movies = ratings['MovieID'].value_counts().nlargest(top_k).index
    filtered_ratings = ratings[ratings['MovieID'].isin(top_movies)].copy()

    movie_to_arm = {m_id: idx for idx, m_id in enumerate(top_movies)}
    filtered_ratings[ARM_COLUMN] = filtered_ratings['MovieID'].map(movie_to_arm)

    df = filtered_ratings.merge(users, on='UserID', how='left')

    df = pd.get_dummies(df, columns=['Gender', 'Age', 'Occupation'], dtype=float)

    feature_cols = [c for c in df.columns
                    if c.startswith('Gender_') or c.startswith('Age_') or c.startswith('Occupation_')]

    df[REWARD_COLUMN] = (df['Rating'] >= 4).astype(float)

    return df, feature_cols


def positive_rate_by_arm(df: pd.DataFrame) -> pd.DataFrame:
    """Return the share of ratings >= 4 (``mean``) and the rating ``count`` per arm."""
    return df.groupby(ARM_COLUMN)[REWARD_COLUMN].agg(['mean', 'count'])

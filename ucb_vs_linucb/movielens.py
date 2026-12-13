import os

import pandas as pd


def load_movielens(data_dir='data', top_k=20):
    ratings_path = os.path.join(data_dir, 'ratings.dat')
    users_path = os.path.join(data_dir, 'users.dat')

    ratings_cols = ['UserID', 'MovieID', 'Rating', 'Timestamp']
    ratings = pd.read_csv(ratings_path, sep='::', names=ratings_cols, engine='python', encoding='latin-1')
    
    users_cols = ['UserID', 'Gender', 'Age', 'Occupation', 'Zip-code']
    users = pd.read_csv(users_path, sep='::', names=users_cols, engine='python', encoding='latin-1')
    
    top_movies = ratings['MovieID'].value_counts().nlargest(top_k).index
    filtered_ratings = ratings[ratings['MovieID'].isin(top_movies)].copy()
    
    movie_to_arm = {m_id: idx for idx, m_id in enumerate(top_movies)}
    filtered_ratings['Arm'] = filtered_ratings['MovieID'].map(movie_to_arm)
    
    df = filtered_ratings.merge(users, on='UserID', how='left')
    
    df = pd.get_dummies(df, columns=['Gender', 'Age', 'Occupation'], dtype=float)
    
    feature_cols = [c for c in df.columns if c.startswith('Gender_') or c.startswith('Age_') or c.startswith('Occupation_')]
    
    df['Reward'] = (df['Rating'] >= 4).astype(float)
    
    return df, feature_cols

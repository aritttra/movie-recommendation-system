import streamlit as st
import pandas as pd
import requests
import pickle
import os
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PKL_PATH = 'movie_data.pkl'

@st.cache_resource
def load_data():
    if not os.path.exists(PKL_PATH):
        with st.spinner("First run: building recommendation model from CSVs (this takes ~1 min)..."):
            credits = pd.read_csv('tmdb_5000_credits.csv')
            movies_df = pd.read_csv('tmdb_5000_movies.csv')
            movies_df = movies_df.merge(credits, on='title')
            movies_df = movies_df[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

            def convert(obj):
                return [i['name'] for i in ast.literal_eval(obj)]

            movies_df['genres'] = movies_df['genres'].apply(convert)
            movies_df['keywords'] = movies_df['keywords'].apply(convert)
            movies_df['cast'] = movies_df['cast'].apply(lambda x: [i['name'] for i in ast.literal_eval(x)[:3]])
            movies_df['crew'] = movies_df['crew'].apply(lambda x: [i['name'] for i in ast.literal_eval(x) if i['job'] == 'Director'])
            movies_df['tags'] = movies_df['genres'] + movies_df['keywords'] + movies_df['cast'] + movies_df['crew']
            movies_df['tags'] = movies_df['tags'].apply(lambda x: " ".join(x).lower())
            movies_df = movies_df[['movie_id', 'title', 'overview', 'tags']]

            tfidf = TfidfVectorizer(stop_words='english')
            tfidf_matrix = tfidf.fit_transform(movies_df['tags'])
            cos_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

            with open(PKL_PATH, 'wb') as f:
                pickle.dump((movies_df, cos_sim), f)
    else:
        with open(PKL_PATH, 'rb') as f:
            movies_df, cos_sim = pickle.load(f)

    return movies_df, cos_sim

movies, cosine_sim = load_data()

# Function to get movie recommendations
def get_recommendations(title, cosine_sim=cosine_sim):
    idx = movies[movies['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]  # Get top 10 similar movies
    movie_indices = [i[0] for i in sim_scores]
    return movies[['title', 'movie_id']].iloc[movie_indices]

# Fetch movie poster from TMDB API
def fetch_poster(movie_id):
    api_key = '7b995d3c6fd91a2284b4ad8cb390c7b8'  # Replace with your TMDB API key
    url = f'https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}'
    response = requests.get(url)
    data = response.json()
    poster_path = data['poster_path']
    full_path = f"https://image.tmdb.org/t/p/w500{poster_path}"
    return full_path

# Streamlit UI
st.title("Movie Recommendation System")

selected_movie = st.selectbox("Select a movie:", movies['title'].values)

if st.button('Recommend'):
    recommendations = get_recommendations(selected_movie)
    st.write("Top 10 recommended movies:")

    # Create a 2x5 grid layout
    for i in range(0, 10, 5):  # Loop over rows (2 rows, 5 movies each)
        cols = st.columns(5)  # Create 5 columns for each row
        for col, j in zip(cols, range(i, i+5)):
            if j < len(recommendations):
                movie_title = recommendations.iloc[j]['title']
                movie_id = recommendations.iloc[j]['movie_id']
                poster_url = fetch_poster(movie_id)
                with col:
                    st.image(poster_url, width=130)
                    st.write(movie_title)


import streamlit as st
import pickle
import pandas as pd
import requests

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- FETCH MOVIE POSTER ---------------- #

@st.cache_data
def fetch_poster(movie_id):

    api_key = "46e518343615579495563da2d51c4318"

    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}&language=en-US"

    try:

        response = requests.get(url, timeout=10)

        data = response.json()

        poster_path = data.get('poster_path')

        if poster_path:

            return "https://image.tmdb.org/t/p/w500/" + poster_path

        else:

            return "https://dummyimage.com/300x450/cccccc/000000&text=No+Poster"

    except requests.exceptions.RequestException as e:

        print("Connection Error:", e)

        return "https://dummyimage.com/300x450/cccccc/000000&text=No+Poster"


# ---------------- LOAD MOVIE DATA ---------------- #

movies_dict = pickle.load(open('movie_dict.pkl', 'rb'))

movies = pd.DataFrame(movies_dict)



# ---------------- CREATE SIMILARITY MATRIX ---------------- #

cv = CountVectorizer(max_features=5000, stop_words='english')

vectors = cv.fit_transform(movies['tags']).toarray()

similarity = cosine_similarity(vectors)


# ---------------- RECOMMENDATION FUNCTION ---------------- #

def recommend(movie):

    movie_index = movies[movies["title"] == movie].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    recommended_movies_posters = []

    for i in movies_list:

        movie_id = movies.iloc[i[0]].id

        recommended_movies.append(
            movies.iloc[i[0]].title
        )

        recommended_movies_posters.append(
            fetch_poster(movie_id)
        )

    return recommended_movies, recommended_movies_posters


# ---------------- STREAMLIT UI ---------------- #

st.set_page_config(
    page_title="Movie Recommender",
    layout="wide"
)

st.markdown("""
    <style>

    .main {
        max-width: 1000px;
        padding-top: 2rem;
    }

    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        font-size: 18px;
        font-weight: bold;
    }

    </style>
""", unsafe_allow_html=True)


st.markdown("""
<h1 style='
text-align:center;
font-size:55px;
font-family:sans-serif;
font-weight:700;
letter-spacing:2px;
'>
🍿 Movie Recommender System
</h1>
""", unsafe_allow_html=True)

st.write("")


left, center, right = st.columns([1, 2, 1])

with center:

    selected_movie_name = st.selectbox(
        "🎥 Select a movie",
        movies["title"].values
    )

    recommend_button = st.button("Recommend")


st.write("")


if recommend_button:

    names, posters = recommend(selected_movie_name)

    st.write("## Recommended Movies")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.image(posters[0], width=200)
        st.markdown(
            f"<h5 style='text-align:center;'>{names[0]}</h5>",
            unsafe_allow_html=True
        )

    with col2:
        st.image(posters[1], width=200)
        st.markdown(
            f"<h5 style='text-align:center;'>{names[1]}</h5>",
            unsafe_allow_html=True
        )

    with col3:
        st.image(posters[2], width=200)
        st.markdown(
            f"<h5 style='text-align:center;'>{names[2]}</h5>",
            unsafe_allow_html=True
        )

    with col4:
        st.image(posters[3], width=200)
        st.markdown(
            f"<h5 style='text-align:center;'>{names[3]}</h5>",
            unsafe_allow_html=True
        )

    with col5:
        st.image(posters[4], width=200)
        st.markdown(
            f"<h5 style='text-align:center;'>{names[4]}</h5>",
            unsafe_allow_html=True
        )


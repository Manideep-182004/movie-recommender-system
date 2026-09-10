import html

import streamlit as st

from langchain_core.messages import HumanMessage

from graph import graph


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #0f172a 0%,
            #111827 50%,
            #1e1b4b 100%
        );
    }

    .block-container {
        max-width: 1200px;
        padding-top: 3rem;
        padding-bottom: 4rem;
    }

    .movie-header {
        text-align: center;
        margin-bottom: 35px;
    }

    .movie-header h1 {
        font-size: 48px;
        font-weight: 800;
        color: white;
        margin-bottom: 10px;
    }

    .movie-header p {
        font-size: 18px;
        color: #cbd5e1;
    }

    .selection-title {
        color: white;
        font-size: 20px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 10px;
    }

    .stButton > button {
        width: 100%;
        height: 50px;
        border-radius: 12px;
        border: none;
        font-size: 17px;
        font-weight: 700;

        background: linear-gradient(
            90deg,
            #7c3aed,
            #db2777
        );

        color: white;
    }

    .stButton > button:hover {
        transform: scale(1.02);
        color: white;
    }

    .recommendation-heading {
        color: white;
        font-size: 30px;
        font-weight: 750;
        margin-top: 45px;
        margin-bottom: 25px;
    }

    .movie-title {
        color: white;
        text-align: center;
        font-size: 16px;
        font-weight: 600;
        margin-top: 12px;
        line-height: 1.3;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    """
    <div class="movie-header">
        <h1>🎬 Movie Recommendation System</h1>
        <p>
            Discover movies you'll love based on your
            favorite films.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MOVIE INPUT
# ============================================================

left, center, right = st.columns(
    [1, 2, 1]
)

with center:

    st.markdown(
        """
        <div class="selection-title">
            🎥 Choose a movie
        </div>
        """,
        unsafe_allow_html=True
    )

    user_query = st.text_input(
        "Ask about a movie",
        placeholder=(
            "Movies similar to Interstellar..."
        ),
        label_visibility="collapsed"
    )

    st.write("")

    recommend_button = st.button(
        "🍿 Recommend Movies"
    )


# ============================================================
# RECOMMENDATIONS
# ============================================================

if recommend_button:

    if not user_query.strip():

        st.warning(
            "Please enter a movie request."
        )

    else:

        with st.spinner(
            "🎬 Finding movies..."
        ):

            try:

                result = graph.invoke({

                    "messages": [
                        HumanMessage(
                            content=user_query
                        )
                    ],

                    "movie_name": "",

                    "movie_exists": False,

                    "recommendations": [],

                    "search_results": [],

                    "movie_details": []
                })

            except Exception as e:

                st.error(
                    f"Something went wrong: {e}"
                )

                st.stop()

        details = result.get(
            "movie_details",
            []
        )

        st.write("")

        st.markdown(
            """
            <div class="recommendation-heading">
                🎯 Recommendations
            </div>
            """,
            unsafe_allow_html=True
        )

        # ====================================================
        # NO RESULTS
        # ====================================================

        if not details:

            st.warning(
                "Sorry, I couldn't find "
                "valid movie recommendations."
            )

        else:

            # =================================================
            # ONLY DISPLAY VALID MOVIES
            # =================================================

            valid_movies = []

            for movie in details:

                title = movie.get(
                    "title"
                )

                poster_path = movie.get(
                    "poster_path"
                )

                if title and poster_path:

                    valid_movies.append(movie)

            # Limit UI to 5
            valid_movies = valid_movies[:5]

            if not valid_movies:

                st.warning(
                    "No movies with posters "
                    "were found."
                )

            else:

                columns = st.columns(
                    len(valid_movies)
                )

                for col, movie in zip(
                    columns,
                    valid_movies
                ):

                    with col:

                        # -------------------------------------
                        # POSTER
                        # -------------------------------------

                        poster_url = (
                            "https://image.tmdb.org/t/p/w500"
                            + movie["poster_path"]
                        )

                        st.image(
                            poster_url,
                            width="stretch"
                        )

                        # -------------------------------------
                        # TITLE
                        # -------------------------------------

                        safe_title = html.escape(
                            str(
                                movie.get(
                                    "title",
                                    "Unknown"
                                )
                            )
                        )

                        st.markdown(
                            f"""
                            <div class="movie-title">
                                {safe_title}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        # -------------------------------------
                        # RATING
                        # -------------------------------------

                        rating = movie.get(
                            "rating"
                        )

                        if rating is not None:

                            st.write(
                                f"⭐ Rating: {rating}"
                            )

                        else:

                            st.write(
                                "⭐ Rating: "
                                "Not available"
                            )

                        # -------------------------------------
                        # RUNTIME
                        # -------------------------------------

                        runtime = movie.get(
                            "runtime"
                        )

                        if runtime is not None:

                            st.write(
                                f"⏱ Runtime: "
                                f"{runtime} min"
                            )

                        else:

                            st.write(
                                "⏱ Runtime: "
                                "Not available"
                            )
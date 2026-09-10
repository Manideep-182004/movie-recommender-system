from langchain_core.tools import tool

from recommender import (
    recommend,
    movie_exists
)


# ============================================================
# RECOMMEND MOVIES TOOL
# ============================================================

@tool
def recommend_movies(movie_name: str) -> list:
    """
    Recommend candidate movies similar to the given movie.
    Returns up to 30 movie titles and TMDB IDs.
    """

    return recommend(movie_name)


# ============================================================
# CHECK MOVIE EXISTS TOOL
# ============================================================

@tool
def check_movie_exists(movie_name: str) -> bool:
    """
    Check whether a movie exists in the local dataset.
    """

    return movie_exists(movie_name)

from groq import Groq
import streamlit as st


@tool
def llm_recommend_movies(movie_name: str) -> list:
    """
    Use Groq GPT-OSS-20B to recommend movies
    when the movie is not available in the local dataset.
    """

    client = Groq(
        api_key=st.secrets["GROQ_API_KEY"]
    )

    prompt = f"""
    Recommend exactly 5 movies similar to "{movie_name}".

    Rules:
    - Return exactly 5 movie titles.
    - Use only real released movies.
    - Do not recommend "{movie_name}".
    - Prefer Indian movies when appropriate.
    - Consider genre, story, themes, culture, setting, and tone.
    - Output ONLY the 5 movie titles.
    - One title per line.
    - No numbering.
    - No explanations.
    - Do not describe your reasoning.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_completion_tokens=1000
    )

    content = response.choices[0].message.content.strip()
    print("GROQ CONTENT:", repr(content))
    if len(content.splitlines()) < 5:
        print("GROQ DID NOT RETURN 5 MOVIE RECOMMENDATIONS")
        return []

    titles = content.splitlines()
    recommendations = []

    for title in titles:

        title = title.strip()

        if not title:
            continue

        recommendations.append({
            "title": title
        })

    return recommendations[:5]
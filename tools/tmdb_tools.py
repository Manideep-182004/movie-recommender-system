import time
import requests
import streamlit as st

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from langchain_core.tools import tool


# ============================================================
# TMDB SESSION
# ============================================================

session = requests.Session()

retry_strategy = Retry(
    total=5,
    connect=5,
    read=5,
    status=5,
    backoff_factor=2,
    status_forcelist=[
        429,
        500,
        502,
        503,
        504
    ],
    allowed_methods=["GET"],
    respect_retry_after_header=True
)

adapter = HTTPAdapter(
    max_retries=retry_strategy
)

session.mount("https://", adapter)
session.mount("http://", adapter)


# ============================================================
# SEARCH MOVIE
# ============================================================

@tool
def search_movie(movie_name: str) -> list:
    """
    Search TMDB for a movie by title.
    Returns TMDB movie IDs and basic movie information.
    """

    access_token = st.secrets["TMDB_ACCESS_TOKEN"]

    url = "https://api.themoviedb.org/3/search/movie"

    params = {
        "query": movie_name,
        "language": "en-US"
    }

    headers = {
        "Authorization": f"Bearer {access_token}",
        "accept": "application/json"
    }

    try:

        response = session.get(
            url,
            params=params,
            headers=headers,
            timeout=30
        )

        print(
            f"TMDB SEARCH | '{movie_name}' | "
            f"STATUS={response.status_code}"
        )

        if response.status_code != 200:
            return []

        data = response.json()

        results = []

        for movie in data.get("results", [])[:5]:

            results.append({
                "title": movie.get("title"),
                "movie_id": movie.get("id"),
                "release_date": movie.get("release_date"),
                "overview": movie.get("overview"),
                "poster_path": movie.get("poster_path")
            })

        print(
            f"TMDB SEARCH RESULTS: {len(results)}"
        )

        return results

    except requests.exceptions.RequestException as e:

        print(
            f"TMDB SEARCH FAILED: {e}"
        )

        return []


# ============================================================
# TMDB RECOMMENDATIONS
# ============================================================

@tool
def get_tmdb_recommendations(movie_id: int) -> list:
    """
    Get movie recommendations directly from TMDB
    using a TMDB movie ID.
    """

    access_token = st.secrets["TMDB_ACCESS_TOKEN"]

    url = (
        f"https://api.themoviedb.org/3/movie/"
        f"{movie_id}/recommendations"
    )

    params = {
        "language": "en-US",
        "page": 1
    }

    headers = {
        "Authorization": f"Bearer {access_token}",
        "accept": "application/json"
    }

    try:

        response = session.get(
            url,
            params=params,
            headers=headers,
            timeout=30
        )

        print(
            f"TMDB RECOMMENDATIONS | "
            f"ID={movie_id} | "
            f"STATUS={response.status_code}"
        )

        if response.status_code != 200:
            return []

        data = response.json()

        recommendations = []

        for movie in data.get("results", []):

            movie_id = movie.get("id")

            if not movie_id:
                continue

            recommendations.append({
                "movie_id": movie_id,
                "title": movie.get("title"),
                "release_date": movie.get(
                    "release_date"
                ),
                "overview": movie.get(
                    "overview"
                ),
                "poster_path": movie.get(
                    "poster_path"
                ),
                "rating": movie.get(
                    "vote_average"
                )
            })

        print(
            f"TMDB RECOMMENDATIONS FOUND: "
            f"{len(recommendations)}"
        )

        return recommendations

    except requests.exceptions.RequestException as e:

        print(
            f"TMDB RECOMMENDATIONS FAILED: {e}"
        )

        return []


# ============================================================
# GET DETAILS FOR ONE MOVIE
# ============================================================

@tool
def get_movie_details(movie_id: int) -> dict:
    """
    Get complete movie details from TMDB.
    """

    access_token = st.secrets["TMDB_ACCESS_TOKEN"]

    url = (
        f"https://api.themoviedb.org/3/movie/"
        f"{movie_id}"
    )

    params = {
        "language": "en-US"
    }

    headers = {
        "Authorization": f"Bearer {access_token}",
        "accept": "application/json"
    }

    try:

        response = session.get(
            url,
            params=params,
            headers=headers,
            timeout=30
        )

        print(
            f"TMDB DETAILS | "
            f"ID={movie_id} | "
            f"STATUS={response.status_code}"
        )

        if response.status_code != 200:

            return {
                "movie_id": movie_id,
                "title": None,
                "rating": None,
                "runtime": None,
                "poster_path": None,
                "error": (
                    f"HTTP {response.status_code}"
                )
            }

        data = response.json()

        return {
            "movie_id": data.get("id"),
            "title": data.get("title"),
            "rating": data.get("vote_average"),
            "runtime": data.get("runtime"),
            "overview": data.get("overview"),
            "release_date": data.get(
                "release_date"
            ),
            "poster_path": data.get(
                "poster_path"
            ),
            "genres": [
                genre["name"]
                for genre in data.get(
                    "genres", []
                )
            ]
        }

    except requests.exceptions.RequestException as e:

        print(
            f"TMDB DETAILS FAILED | "
            f"ID={movie_id} | {e}"
        )

        return {
            "movie_id": movie_id,
            "title": None,
            "rating": None,
            "runtime": None,
            "poster_path": None,
            "error": str(e)
        }


# ============================================================
# GET DETAILS FOR MULTIPLE MOVIES
# ============================================================

@tool
def get_movies_details(movie_ids: list[int]) -> list:
    """
    Get complete TMDB details for multiple movies.
    """

    results = []

    for movie_id in movie_ids:

        details = get_movie_details.invoke({
            "movie_id": int(movie_id)
        })

        if details and not details.get("error"):
            results.append(details)

        time.sleep(0.2)

    return results
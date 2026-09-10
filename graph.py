from typing import TypedDict
import re
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END

from tools.movie_tools import (
    recommend_movies,
    check_movie_exists,
    llm_recommend_movies
)

from tools.tmdb_tools import (
    get_movies_details,
    search_movie,
)


# ============================================================
# STATE
# ============================================================

class MovieState(TypedDict):
    messages: list
    movie_name: str
    movie_exists: bool
    recommendations: list
    search_results: list
    movie_details: list


# ============================================================
# LLM
# ============================================================

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# ============================================================
# 1. EXTRACT MOVIE NAME
# ============================================================

def extract_movie_node(state: MovieState):

    user_query = state["messages"][0].content

    prompt = f"""
Extract the movie title from the user's request.

Rules:
1. Return ONLY the movie title.
2. Preserve the spelling used by the user.
3. Do not add explanations.
4. Do not recommend anything.

User request:
{user_query}

Movie title:
"""

    response = llm.invoke(prompt)

    movie_name = response.content.strip()
    movie_name = movie_name.strip('"').strip("'")

    print(
        f"\nEXTRACTED MOVIE: {movie_name}"
    )

    return {
        "movie_name": movie_name
    }


# ============================================================
# 2. CHECK LOCAL DATASET
# ============================================================

def check_movie_node(state: MovieState):

    movie_name = state["movie_name"]

    exists = check_movie_exists.invoke({
        "movie_name": movie_name
    })

    print(
        f"LOCAL SEARCH: '{movie_name}' "
        f"EXISTS={exists}"
    )

    return {
        "movie_exists": exists
    }


# ============================================================
# 3. LOCAL RECOMMENDATION
# ============================================================

def recommendation_node(state: MovieState):

    movie_name = state["movie_name"]

    print("\n" + "=" * 60)
    print("USING LOCAL SIMILARITY SYSTEM")
    print("=" * 60)

    recommendations = recommend_movies.invoke({
        "movie_name": movie_name
    })

    print(
        f"LOCAL RECOMMENDATIONS: "
        f"{len(recommendations)}"
    )

    for i, movie in enumerate(
        recommendations,
        start=1
    ):

        print(
            f"{i}. {movie.get('title')} "
            f"| ID={movie.get('movie_id')}"
        )

    return {
        "recommendations": recommendations
    }


# ============================================================
# 4. TMDB FALLBACK
# ============================================================

def search_movie_node(state: MovieState):

    movie_name = state["movie_name"]

    print("\n" + "=" * 60)
    print("MOVIE NOT FOUND LOCALLY")
    print("=" * 60)

    print(f"USING GROQ FOR RECOMMENDATIONS: {movie_name}")

    # --------------------------------------------------------
    # STEP 1: Ask Groq for movie recommendations
    # --------------------------------------------------------

    llm_recommendations = llm_recommend_movies.invoke({
        "movie_name": movie_name
    })

    print("\nGROQ RECOMMENDATIONS")

    for movie in llm_recommendations:
        print(movie["title"])

    # --------------------------------------------------------
    # STEP 2: Search each recommendation on TMDB
    # --------------------------------------------------------

    verified_movies = []

    for movie in llm_recommendations:

        title = movie["title"]

        results = search_movie.invoke({
            "movie_name": title
        })

        if not results:
            print(f"TMDB NOT FOUND: {title}")
            continue

        best_match = None

        normalized_title = title.lower().strip()

        # 1. Exact title match
        for result in results:
            tmdb_title = result.get("title", "").lower().strip()

            if tmdb_title == normalized_title:
                best_match = result
                break

        # 2. If no exact match, check whether the input
        #    title is contained in the TMDB title
        if best_match is None:
            for result in results:
                tmdb_title = result.get("title", "").lower().strip()

                if normalized_title in tmdb_title:
                    best_match = result
                    break

        # 3. If still no match, skip this recommendation
        if best_match is None:
            print(f"NO ACCURATE TMDB MATCH: {title}")
            continue

        print(
            f"TMDB MATCH: {title} "
            f"→ {best_match.get('title')} "
            f"| ID={best_match.get('movie_id')}"
        )

        verified_movies.append(best_match)

    print(
        f"\nVERIFIED MOVIES: "
        f"{len(verified_movies)}"
    )

    return {
        "search_results": verified_movies
    }

# ============================================================
# 5. ROUTING
# ============================================================

def route_movie(state: MovieState):

    if state["movie_exists"]:
        return "recommend"

    return "search"


# ============================================================
# 6. GET TMDB DETAILS
# ============================================================



def movie_details_node(state: MovieState):

    # --------------------------------------------------------
    # Get recommendations from the correct source
    # --------------------------------------------------------

    if state["movie_exists"]:
        recommendations = state["recommendations"]
    else:
        recommendations = state["search_results"]

    # --------------------------------------------------------
    # Extract only movie IDs
    # --------------------------------------------------------

    movie_ids = [
        movie.get("movie_id")
        for movie in recommendations
        if movie.get("movie_id")
    ]

    print("\n" + "=" * 60)
    print("MOVIES SENT TO TMDB:", len(movie_ids))
    print("=" * 60)

    print(movie_ids)

    # --------------------------------------------------------
    # No movies found
    # --------------------------------------------------------

    if not movie_ids:

        print("NO MOVIE IDS FOUND")

        return {
            "movie_details": []
        }

    # --------------------------------------------------------
    # Get details from TMDB
    # IMPORTANT: use movie_ids, NOT movies
    # --------------------------------------------------------

    details = get_movies_details.invoke({
        "movie_ids": movie_ids[:5]
    })

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("TMDB RETURNED:", len(details))
    print("=" * 60)

    for movie in details:

        print(
            movie.get("title")
        )

    return {
        "movie_details": details
    }

# ============================================================
# 6.1 ROUTE AFTER TMDB DETAILS
# ============================================================

def route_after_details(state: MovieState):

    if state["movie_details"]:
        return "final_answer"

    return "end"

# ============================================================
# 7. FINAL ANSWER
# ============================================================

def final_answer_node(state: MovieState):

    details = state["movie_details"]

    user_message = state["messages"][0].content

    prompt = f"""
You are a movie recommendation assistant.

User request:
{user_message}

Here are the movies retrieved by the recommendation system:

{details}

Present the movies clearly.

For every movie include:

- Movie title
- Rating
- Runtime

Rules:

1. Do not invent information.
2. Do not change movie titles.
3. Do not change ratings.
4. Do not change runtimes.
5. Do not add movies that are not in the provided data.
6. Do not remove movies.
7. If rating is missing, say "Not available".
8. If runtime is missing, say "Not available".
"""

    response = llm.invoke([
        HumanMessage(
            content=prompt
        )
    ])

    return {
        "messages": (
            state["messages"] +
            [response]
        )
    }


# ============================================================
# BUILD GRAPH
# ============================================================

graph_builder = StateGraph(
    MovieState
)


# ============================================================
# NODES
# ============================================================

graph_builder.add_node(
    "extract_movie",
    extract_movie_node
)

graph_builder.add_node(
    "check_movie",
    check_movie_node
)

graph_builder.add_node(
    "recommend",
    recommendation_node
)

graph_builder.add_node(
    "search",
    search_movie_node
)

graph_builder.add_node(
    "tmdb_details",
    movie_details_node
)

graph_builder.add_node(
    "final_answer",
    final_answer_node
)


# ============================================================
# EDGES
# ============================================================

graph_builder.add_edge(
    START,
    "extract_movie"
)

graph_builder.add_edge(
    "extract_movie",
    "check_movie"
)


graph_builder.add_conditional_edges(
    "check_movie",
    route_movie,
    {
        "recommend": "recommend",
        "search": "search"
    }
)


graph_builder.add_edge(
    "recommend",
    "tmdb_details"
)

graph_builder.add_edge(
    "search",
    "tmdb_details"
)

graph_builder.add_conditional_edges(
    "tmdb_details",
    route_after_details,
    {
        "final_answer": "final_answer",
        "end": END
    }
)

graph_builder.add_edge(
    "final_answer",
    END
)


# ============================================================
# COMPILE
# ============================================================

graph = graph_builder.compile()


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    result = graph.invoke({

        "messages": [
            HumanMessage(
                content=(
                    "Give me movies similar to "
                    "Interstellar and tell me "
                    "their ratings and runtimes."
                )
            )
        ],

        "movie_name": "",

        "movie_exists": False,

        "recommendations": [],

        "search_results": [],

        "movie_details": []
    })

    print(
        "\nFINAL ANSWER:\n"
    )

    print(
        result["messages"][-1].content
    )
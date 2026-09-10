import pickle
import pandas as pd
import unicodedata
import re


# ============================================================
# LOAD MOVIE DATA
# ============================================================

movies_dict = pickle.load(
    open("movie_dict.pkl", "rb")
)

movies = pd.DataFrame(movies_dict)

similarity = pickle.load(
    open("similarity.pkl", "rb")
)


# ============================================================
# NORMALIZE TITLE
# ============================================================

def normalize_title(title):
    """
    Convert movie titles into a comparable form.

    Example:

    Bāhubali
    Bahubali
    BAHUBALI

    all become:

    bahubali
    """

    if not title:
        return ""

    # Convert accented characters
    # Bāhubali -> Bahubali
    title = unicodedata.normalize(
        "NFKD",
        str(title)
    )

    title = "".join(
        char
        for char in title
        if not unicodedata.combining(char)
    )

    # Lowercase
    title = title.lower()

    # Remove spaces, :, -, etc.
    title = re.sub(
        r"[^a-z0-9]",
        "",
        title
    )

    return title


# ============================================================
# FIND MOVIE INDEX
# ============================================================

def find_movie_index(movie_name):

    query = normalize_title(movie_name)

    if not query:
        return None

    # ========================================================
    # 1. EXACT NORMALIZED MATCH
    # ========================================================

    for index, title in movies["title"].items():

        if normalize_title(title) == query:

            return index

    # ========================================================
    # 2. PARTIAL MATCH
    # ========================================================

    candidates = []

    for index, title in movies["title"].items():

        normalized = normalize_title(title)

        if query in normalized:

            candidates.append(
                (index, title)
            )

    # ========================================================
    # 3. IF ONE MATCH
    # ========================================================

    if len(candidates) == 1:

        return candidates[0][0]

    # ========================================================
    # 4. IF MULTIPLE MATCHES
    # ========================================================

    if candidates:

        # Prefer "The Beginning" when the user
        # enters only the base franchise name.
        for index, title in candidates:

            normalized = normalize_title(title)

            if "thebeginning" in normalized:

                return index

        # Otherwise use the first candidate
        return candidates[0][0]

    # ========================================================
    # NO MATCH
    # ========================================================

    return None


# ============================================================
# CHECK MOVIE EXISTS
# ============================================================

def movie_exists(movie_name):

    index = find_movie_index(movie_name)

    exists = index is not None

    print(
        f"LOCAL SEARCH: '{movie_name}' "
        f"EXISTS={exists}"
    )

    if exists:

        print(
            f"MATCHED MOVIE: "
            f"{movies.iloc[index]['title']}"
        )

    return exists


# ============================================================
# RECOMMEND MOVIES
# ============================================================

def recommend(movie_name):

    movie_index = find_movie_index(
        movie_name
    )

    # --------------------------------------------------------
    # Movie not found
    # --------------------------------------------------------

    if movie_index is None:

        print(
            f"LOCAL MOVIE NOT FOUND: "
            f"{movie_name}"
        )

        return []

    matched_title = movies.iloc[
        movie_index
    ]["title"]

    print(
        f"RECOMMENDING FOR: "
        f"{matched_title}"
    )

    # --------------------------------------------------------
    # Similarity scores
    # --------------------------------------------------------

    distances = similarity[
        movie_index
    ]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )

    # Skip the movie itself
    movies_list = movies_list[1:31]

    recommendations = []

    for item in movies_list:

        index = item[0]

        movie_id = int(
            movies.iloc[index].id
        )

        movie_title = movies.iloc[
            index
        ].title

        recommendations.append({

            "title": movie_title,

            "movie_id": movie_id

        })


    print(
        f"LOCAL RECOMMENDATIONS: "
        f"{len(recommendations)}"
    )

    return recommendations
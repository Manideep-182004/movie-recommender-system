# AI Movie Recommendation System

An AI-powered movie recommendation system built using Python, Streamlit, LangChain, LangGraph, Ollama, Groq, and TMDB.

The system uses a hybrid recommendation approach:

- For movies available in the local dataset, it uses content-based filtering with CountVectorizer and cosine similarity.
- For movies not available in the local dataset, it uses Groq GPT-OSS-120B to generate recommendations.
- Recommended movies are verified and enriched using the TMDB API.

## Features

- Movie recommendations based on movie content
- AI-powered fallback recommendations
- Movie title extraction using Qwen 2.5
- Content-based filtering using CountVectorizer
- Cosine similarity for finding similar movies
- TMDB integration for movie information and posters
- Displays movie ratings and runtime
- LangGraph-based recommendation workflow
- Interactive Streamlit interface

## How It Works

```text
User enters a movie name
        |
        v
Qwen 2.5 extracts the movie title
        |
        v
Check local movie dataset
        |
     +--+--+
     |     |
   Found  Not Found
     |     |
     v     v
CountVectorizer    Groq GPT-OSS-120B
+ Cosine           generates 5 movies
Similarity              |
     |                  v
     |             TMDB verification
     |                  |
     +--------+---------+
              |
              v
       TMDB movie details
              |
              v
       Streamlit displays
       recommendations
```

## Technologies Used

- Python
- Streamlit - User interface
- LangChain - LLM and tool integration
- LangGraph - Workflow orchestration
- Ollama - Local Qwen 2.5 model
- Groq - LLM fallback recommendations
- Scikit-learn - CountVectorizer and cosine similarity
- Pandas - Data processing
- TMDB API - Movie information and posters

## Project Structure

```text
movies-recommender-system/
|
├── app.py
├── graph.py
├── recommender.py
├── movie_dict.pkl
├── count_vectorizer.pkl
|
├── tools/
│   ├── movie_tools.py
│   └── tmdb_tools.py
|
├── .streamlit/
│   └── secrets.toml
|
└── README.md
```

## Recommendation System

### Local Recommendation

For movies available in the local dataset, the system uses:

```text
Movie Data
    |
    v
CountVectorizer
    |
    v
Cosine Similarity
    |
    v
Top Similar Movies
```

Movie information is converted into text features using CountVectorizer. Cosine similarity is then used to identify movies with similar content.

The local dataset contains approximately 4,800 movies.

### AI Fallback

If the requested movie is not available in the local dataset, Groq GPT-OSS-120B generates five movie recommendations.

The generated movie titles are then searched on TMDB to verify the movies and retrieve their information.

### TMDB Integration

TMDB is used to retrieve:

- Movie title
- Rating
- Runtime
- Release date
- Overview
- Genres
- Poster

## Installation

Clone the repository:

```bash
git clone https://github.com/Manideep-182004/movie-recommender-system.git
cd movie-recommender-system
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## API Configuration

Create the following file:

```text
.streamlit/secrets.toml
```

Add your API keys:

```toml
GROQ_API_KEY = "your_groq_api_key"
TMDB_API_KEY = "your_tmdb_api_key"
```

Do not upload `secrets.toml` to GitHub.

## Run the Application

Make sure Ollama is running and the Qwen 2.5 model is available.

Then run:

```bash
streamlit run app.py
```

The application will open in your browser.

## Limitations

- Recommendation quality depends on the movies and tags available in the local dataset.
- Some movies may not have sufficiently similar content in the local dataset.
- AI-generated fallback recommendations depend on the LLM output.
- TMDB matching may fail for some movie titles or title variations.

## Future Improvements

- Replace CountVectorizer with TF-IDF or semantic embeddings.
- Improve recommendation quality using sentence-transformer embeddings.
- Add user preference-based recommendations.
- Add genre and language filters.
- Improve recommendation speed through model and API optimization.

## Author

Manideep Akula

GitHub: https://github.com/Manideep-182004
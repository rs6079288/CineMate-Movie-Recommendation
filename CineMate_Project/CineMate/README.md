# CineMate - Smart Movie Recommendation System

CineMate is a Flask + Machine Learning movie recommendation web app.

## Features
- Login and Register
- Dashboard
- Profile page
- Favorite movies
- ML recommendation using TF-IDF + Cosine Similarity
- API endpoints
- New released / now playing movies with poster and rating using TMDB API
- Attractive responsive frontend
- SQLite database

## Setup

```bash
cd CineMate
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open:
```text
http://127.0.0.1:5000
```

## Optional TMDB API
Create `.env` file:

```env
SECRET_KEY=my-secret-key
TMDB_API_KEY=your_tmdb_api_key
```

Without TMDB key, the app uses demo movie data.

## APIs

```text
/api/movies
/api/recommend?q=sci-fi action&limit=6
/api/new-releases
```

## Default Database
SQLite file `instance/cinemate.db` is created automatically when you run app.py.

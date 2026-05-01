import os
import pickle
from datetime import datetime

import pandas as pd
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, session, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.security import generate_password_hash, check_password_hash

load_dotenv()

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "cinemate-dev-secret")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///cinemate.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

DATA_PATH = os.path.join("data", "movies.csv")
MODEL_PATH = "recommender.pkl"
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Favorite(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    movie_title = db.Column(db.String(150), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


def current_user():
    if "user_id" not in session:
        return None
    return User.query.get(session["user_id"])


def login_required(func):
    from functools import wraps
    @wraps(func)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login first.", "warning")
            return redirect(url_for("login"))
        return func(*args, **kwargs)
    return wrapper


def load_movies():
    return pd.read_csv(DATA_PATH)


def build_model():
    movies = load_movies()
    movies["combined"] = movies["title"] + " " + movies["genres"] + " " + movies["overview"]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(movies["combined"])
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": matrix, "movies": movies}, f)
    return vectorizer, matrix, movies


def get_model():
    if not os.path.exists(MODEL_PATH):
        return build_model()
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
    return data["vectorizer"], data["matrix"], data["movies"]


def recommend_movies(query, limit=6):
    vectorizer, matrix, movies = get_model()
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, matrix).flatten()
    top_indices = scores.argsort()[::-1][:limit]
    results = []
    for i in top_indices:
        row = movies.iloc[i]
        results.append({
            "title": row["title"],
            "genres": row["genres"],
            "overview": row["overview"],
            "rating": float(row["rating"]),
            "poster": row["poster"],
            "match": round(float(scores[i]) * 100, 2)
        })
    return results


def fallback_releases():
    movies = load_movies().sort_values("rating", ascending=False).head(8)
    return [
        {
            "title": row.title,
            "poster": row.poster,
            "rating": row.rating,
            "overview": row.overview,
            "release_date": "Demo Data"
        }
        for row in movies.itertuples()
    ]


def fetch_new_releases():
    if not TMDB_API_KEY or TMDB_API_KEY == "paste_your_tmdb_api_key_here":
        return fallback_releases()
    try:
        url = "https://api.themoviedb.org/3/movie/now_playing"
        params = {"api_key": TMDB_API_KEY, "language": "en-US", "page": 1, "region": "IN"}
        response = requests.get(url, params=params, timeout=8)
        response.raise_for_status()
        items = response.json().get("results", [])[:8]
        return [
            {
                "title": m.get("title"),
                "poster": "https://image.tmdb.org/t/p/w500" + m.get("poster_path") if m.get("poster_path") else "",
                "rating": round(m.get("vote_average", 0), 1),
                "overview": m.get("overview", "No overview available."),
                "release_date": m.get("release_date", "")
            }
            for m in items
        ]
    except Exception:
        return fallback_releases()


@app.context_processor
def inject_user():
    return {"user": current_user()}


@app.route("/")
def home():
    return render_template("index.html", releases=fetch_new_releases())


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or not email or not password:
            flash("All fields are required.", "danger")
            return redirect(url_for("register"))
        if User.query.filter_by(email=email).first():
            flash("Email already registered.", "danger")
            return redirect(url_for("login"))
        user = User(name=name, email=email, password_hash=generate_password_hash(password))
        db.session.add(user)
        db.session.commit()
        flash("Registration successful. Please login.", "success")
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password_hash, password):
            session["user_id"] = user.id
            flash("Welcome back to CineMate!", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "danger")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "info")
    return redirect(url_for("home"))


@app.route("/dashboard")
@login_required
def dashboard():
    movies = load_movies()
    stats = {
        "movies": len(movies),
        "avg_rating": round(movies["rating"].mean(), 1),
        "favorites": Favorite.query.filter_by(user_id=session["user_id"]).count(),
        "genres": len(set(" ".join(movies["genres"].tolist()).split()))
    }
    return render_template("dashboard.html", stats=stats, releases=fetch_new_releases(), top=movies.sort_values("rating", ascending=False).head(5).to_dict("records"))


@app.route("/profile")
@login_required
def profile():
    favorites = Favorite.query.filter_by(user_id=session["user_id"]).order_by(Favorite.created_at.desc()).all()
    return render_template("profile.html", favorites=favorites)


@app.route("/recommend", methods=["GET", "POST"])
@login_required
def recommend():
    results = []
    query = ""
    if request.method == "POST":
        query = request.form.get("query", "")
        if query:
            results = recommend_movies(query)
    return render_template("recommend.html", results=results, query=query)


@app.route("/favorite", methods=["POST"])
@login_required
def favorite():
    title = request.form.get("title")
    if title:
        exists = Favorite.query.filter_by(user_id=session["user_id"], movie_title=title).first()
        if not exists:
            db.session.add(Favorite(user_id=session["user_id"], movie_title=title))
            db.session.commit()
            flash(f"{title} added to favorites.", "success")
    return redirect(request.referrer or url_for("dashboard"))


@app.route("/api/recommend")
def api_recommend():
    query = request.args.get("q", "action sci-fi")
    limit = int(request.args.get("limit", 6))
    return jsonify({"query": query, "results": recommend_movies(query, limit)})


@app.route("/api/new-releases")
def api_new_releases():
    return jsonify({"results": fetch_new_releases()})


@app.route("/api/movies")
def api_movies():
    return jsonify(load_movies().to_dict("records"))


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        if not os.path.exists(MODEL_PATH):
            build_model()
    app.run(debug=True)

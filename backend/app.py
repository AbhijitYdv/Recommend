import os
import sqlite3

from flask import Flask, jsonify, request
from flask_cors import CORS

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "cineai.db")
TRENDING_MIN_YEAR = 2021
DEFAULT_LIMIT = 60

app = Flask(__name__)
CORS(app)

SORT_COLUMNS = {
    "rating": "rating DESC",
    "year": "year DESC",
    "title": "title ASC",
    "match": "weighted_rating DESC",
}


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def row_to_movie(row):
    return {
        "id": row["id"],
        "title": row["title"],
        "year": int(row["year"]) if row["year"] is not None else None,
        "runtime_minutes": int(row["runtime_minutes"]) if row["runtime_minutes"] is not None else None,
        "genres": row["genres"].split(",") if row["genres"] else [],
        "rating": row["rating"],
        "votes": row["votes"],
        "score": round(row["weighted_rating"] / 10 * 100),
        "director": row["director"],
    }


@app.route("/api/movies")
def list_movies():
    q = request.args.get("q", "").strip()
    genre = request.args.get("genre", "").strip()
    sort = request.args.get("sort", "rating")
    limit = min(int(request.args.get("limit", DEFAULT_LIMIT)), 200)
    offset = int(request.args.get("offset", 0))

    sql = "SELECT * FROM movies WHERE 1=1"
    params = []
    if q:
        like = f"%{q}%"
        sql += " AND (title LIKE ? OR director LIKE ? OR genres LIKE ?)"
        params += [like, like, like]
    if genre and genre != "All":
        sql += " AND genres LIKE ?"
        params.append(f"%{genre}%")

    sql += " ORDER BY " + SORT_COLUMNS.get(sort, SORT_COLUMNS["rating"])
    sql += " LIMIT ? OFFSET ?"
    params += [limit, offset]

    conn = get_db()
    rows = conn.execute(sql, params).fetchall()
    conn.close()

    movies = [row_to_movie(r) for r in rows]
    if genre and genre != "All":
        movies = [m for m in movies if genre in m["genres"]]
    return jsonify(movies)


@app.route("/api/movies/trending")
def trending_movies():
    limit = min(int(request.args.get("limit", 8)), 50)
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM movies WHERE year >= ? ORDER BY weighted_rating DESC LIMIT ?",
        (TRENDING_MIN_YEAR, limit),
    ).fetchall()
    conn.close()
    return jsonify([row_to_movie(r) for r in rows])


@app.route("/api/movies/top-rated")
def top_rated_movies():
    limit = min(int(request.args.get("limit", 8)), 50)
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM movies ORDER BY weighted_rating DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return jsonify([row_to_movie(r) for r in rows])


@app.route("/api/movies/<movie_id>")
def get_movie(movie_id):
    conn = get_db()
    row = conn.execute("SELECT * FROM movies WHERE id = ?", (movie_id,)).fetchone()
    conn.close()
    if row is None:
        return jsonify({"error": "not found"}), 404
    return jsonify(row_to_movie(row))


if __name__ == "__main__":
    app.run(debug=True, port=5000)

import os
import sqlite3
import urllib.request

import pandas as pd

BASE_URL = "https://datasets.imdbws.com/"
RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
DB_PATH = os.path.join(os.path.dirname(__file__), "data", "cineai.db")
MIN_VOTES = 1000
CONFIDENCE_VOTES = 25000  # "m" in the weighted-rating formula below

FILES = [
    "title.basics.tsv.gz",
    "title.ratings.tsv.gz",
    "title.crew.tsv.gz",
    "name.basics.tsv.gz",
]


def download_files():
    os.makedirs(RAW_DIR, exist_ok=True)
    for name in FILES:
        path = os.path.join(RAW_DIR, name)
        if os.path.exists(path):
            print(f"skip {name} (already downloaded)")
            continue
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(BASE_URL + name, path)


def load_movies():
    path = os.path.join(RAW_DIR, "title.basics.tsv.gz")
    basics = pd.read_csv(path, sep="\t", na_values="\\N", low_memory=False)
    movies = basics[basics["titleType"] == "movie"].copy()
    movies = movies[["tconst", "primaryTitle", "startYear", "runtimeMinutes", "genres"]]
    movies["startYear"] = pd.to_numeric(movies["startYear"], errors="coerce")
    movies["runtimeMinutes"] = pd.to_numeric(movies["runtimeMinutes"], errors="coerce")
    return movies


def load_ratings():
    path = os.path.join(RAW_DIR, "title.ratings.tsv.gz")
    return pd.read_csv(path, sep="\t", na_values="\\N")


def load_directors(movie_ids):
    path = os.path.join(RAW_DIR, "title.crew.tsv.gz")
    crew = pd.read_csv(path, sep="\t", na_values="\\N")
    crew = crew[crew["tconst"].isin(movie_ids)].copy()
    crew["director_id"] = crew["directors"].str.split(",").str[0]
    return crew[["tconst", "director_id"]]


def load_director_names(director_ids):
    path = os.path.join(RAW_DIR, "name.basics.tsv.gz")
    wanted = set(director_ids.dropna())
    matches = []
    for chunk in pd.read_csv(
        path, sep="\t", na_values="\\N",
        usecols=["nconst", "primaryName"], chunksize=200_000,
    ):
        matches.append(chunk[chunk["nconst"].isin(wanted)])
    return pd.concat(matches, ignore_index=True)


def build():
    download_files()

    movies = load_movies()
    ratings = load_ratings()
    movies = movies.merge(ratings, on="tconst", how="inner")
    movies = movies[movies["numVotes"] >= MIN_VOTES]

    directors = load_directors(set(movies["tconst"]))
    movies = movies.merge(directors, on="tconst", how="left")

    names = load_director_names(movies["director_id"])
    names = names.rename(columns={"nconst": "director_id", "primaryName": "director"})
    movies = movies.merge(names, on="director_id", how="left")

    result = movies[[
        "tconst", "primaryTitle", "startYear", "runtimeMinutes",
        "genres", "averageRating", "numVotes", "director",
    ]].rename(columns={
        "tconst": "id",
        "primaryTitle": "title",
        "startYear": "year",
        "runtimeMinutes": "runtime_minutes",
        "averageRating": "rating",
        "numVotes": "votes",
    })

    # Bayesian/weighted rating: pulls low-vote movies toward the global mean
    # so a few hundred inflated votes can't outrank well-established films.
    global_mean = result["rating"].mean()
    v, m = result["votes"], CONFIDENCE_VOTES
    result["weighted_rating"] = (v / (v + m)) * result["rating"] + (m / (v + m)) * global_mean

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    result.to_sql("movies", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX idx_movies_rating ON movies(rating)")
    conn.execute("CREATE INDEX idx_movies_weighted_rating ON movies(weighted_rating)")
    conn.execute("CREATE INDEX idx_movies_year ON movies(year)")
    conn.execute("CREATE INDEX idx_movies_title ON movies(title)")
    conn.commit()
    conn.close()
    print(f"done: {len(result)} movies written to {DB_PATH}")


if __name__ == "__main__":
    build()

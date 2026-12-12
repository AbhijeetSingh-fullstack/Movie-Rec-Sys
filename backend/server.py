import html
import json
import os
import pickle
import random
import re
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT_DIR = Path(__file__).resolve().parent.parent
MOVIES_PKL_PATH = ROOT_DIR / "movies.pkl"


def load_dotenv(path: Path):
    """Load simple KEY=VALUE pairs without requiring an extra dependency."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


load_dotenv(ROOT_DIR / ".env")

ALLOWED_ORIGINS = {
    origin.strip()
    for origin in os.environ.get(
        "CORS_ORIGIN",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
}
POSTER_CACHE = {}
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "").strip()
TMDB_ACCESS_TOKEN = os.environ.get("TMDB_ACCESS_TOKEN", "").strip()
POSTER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    )
}

# Stemmed tokens in movies.pkl -> clean display genre names
GENRE_TOKEN_MAP = {
    "action": "Action",
    "adventur": "Adventure",
    "anim": "Animation",
    "comedi": "Comedy",
    "crime": "Crime",
    "documentari": "Documentary",
    "drama": "Drama",
    "famili": "Family",
    "fantasi": "Fantasy",
    "foreign": "Foreign",
    "histori": "History",
    "horror": "Horror",
    "music": "Music",
    "mysteri": "Mystery",
    "romanc": "Romance",
    "sciencefict": "Sci-Fi",
    "thriller": "Thriller",
    "war": "War",
    "western": "Western",
}


class RecommenderEngine:
    """Loads movies.pkl and computes content-based cosine similarity recommendations."""

    def __init__(self, pkl_path: Path):
        if not pkl_path.exists():
            raise FileNotFoundError(f"Movie dataset not found: {pkl_path}")
        with open(pkl_path, "rb") as f:
            df = pickle.load(f)

        required_columns = {"movie_id", "title", "tags"}
        missing = required_columns.difference(getattr(df, "columns", []))
        if missing:
            raise ValueError(f"movies.pkl is missing required columns: {sorted(missing)}")

        self.df = df.reset_index(drop=True)
        self.df["tags"] = self.df["tags"].fillna("").astype(str)
        self.df["title"] = self.df["title"].fillna("").astype(str)

        self.vectorizer = CountVectorizer(max_features=5000, stop_words="english")
        self.vectors = self.vectorizer.fit_transform(self.df["tags"])

        # Precompute lookup indices and metadata
        self.title_to_idx = {}
        self.id_to_idx = {}
        self.movies_meta = []
        self.genre_counts = {}

        for idx, row in self.df.iterrows():
            title = row["title"]
            movie_id = int(row["movie_id"])
            tags_str = row["tags"]
            tokens = tags_str.split()

            genres = []
            seen_g = set()
            for tok in tokens:
                g = GENRE_TOKEN_MAP.get(tok.lower())
                if g and g not in seen_g:
                    seen_g.add(g)
                    genres.append(g)
                    self.genre_counts[g] = self.genre_counts.get(g, 0) + 1

            # Extract a short readable summary snippet (first sentence or ~160 chars)
            snippet = tags_str
            dot_pos = tags_str.find(".")
            if 20 < dot_pos < 240:
                snippet = tags_str[: dot_pos + 1]
            elif len(tags_str) > 180:
                snippet = tags_str[:180].rsplit(" ", 1)[0] + "..."

            # Extract key tag tokens from the tail of tags (where genres/keywords/cast/crew live)
            tail_tokens = [t for t in tokens[-14:] if len(t) > 2 and t.isalpha()]
            # Deduplicate preserving order
            highlights = list(dict.fromkeys(tail_tokens))[:8]

            meta = {
                "index": idx,
                "movie_id": movie_id,
                "title": title,
                "genres": genres if genres else ["Feature"],
                "snippet": snippet,
                "highlights": highlights,
                "token_set": set(t for t in tokens if len(t) > 2),
                "search_text": f"{title} {' '.join(genres)} {tags_str}".casefold(),
            }
            self.movies_meta.append(meta)
            self.title_to_idx[title.casefold()] = idx
            self.id_to_idx[movie_id] = idx

    def serialize_movie(self, meta: dict, score: float | None = None, shared: list[str] | None = None) -> dict:
        out = {
            "movie_id": meta["movie_id"],
            "title": meta["title"],
            "genres": meta["genres"],
            "snippet": meta["snippet"],
            "highlights": meta["highlights"],
        }
        if score is not None:
            out["similarity"] = round(float(score), 4)
            out["match_percent"] = max(1, min(99, int(round(float(score) * 100))))
        if shared is not None:
            out["shared_tags"] = shared
        return out

    def search(self, query: str = "", genre: str = "", limit: int = 24, offset: int = 0) -> dict:
        q = " ".join(query.strip().casefold().split())
        g = genre.strip()
        query_words = re.findall(r"[a-z0-9]+", q)

        results = []
        for meta in self.movies_meta:
            if g and g != "All" and g not in meta["genres"]:
                continue
            if q:
                title_l = meta["title"].casefold()
                title_words = set(re.findall(r"[a-z0-9]+", title_l))
                search_words = set(re.findall(r"[a-z0-9]+", meta["search_text"]))
                title_matches = sum(word in title_words for word in query_words)
                metadata_matches = sum(word in search_words for word in query_words)

                # Lower rank is better. This keeps the most useful result at
                # the top even when the query also appears in genres/tags.
                if title_l == q:
                    rank = 0                 # Exact title
                elif title_l.startswith(q):
                    rank = 1                 # Title starts with the query
                elif query_words and title_matches == len(query_words):
                    rank = 2                 # Every query word is in the title
                elif query_words and metadata_matches == len(query_words):
                    rank = 3                 # Every query word is in movie data
                elif q in title_l:
                    rank = 4                 # Phrase appears somewhere in title
                elif query_words and title_matches:
                    rank = 5                 # At least one title word matches
                elif q in meta["search_text"] or metadata_matches:
                    rank = 6                 # Partial metadata/tag match
                else:
                    continue

                missing_words = len(query_words) - metadata_matches
                results.append((rank, missing_words, -title_matches, len(title_l), title_l, meta))
            else:
                results.append((0, 0, 0, len(meta["title"]), meta["title"].casefold(), meta))

        results.sort(key=lambda item: item[:-1])
        filtered = [item[-1] for item in results]

        total = len(filtered)
        page = [self.serialize_movie(m) for m in filtered[offset : offset + limit]]
        return {"total": total, "items": page}

    def recommend(self, title: str | None = None, movie_id: int | None = None, k: int = 12) -> dict | None:
        idx = None
        if movie_id is not None and movie_id in self.id_to_idx:
            idx = self.id_to_idx[movie_id]
        elif title:
            key = title.strip().casefold()
            if key in self.title_to_idx:
                idx = self.title_to_idx[key]
            else:
                # Fallback partial match
                for t_l, i in self.title_to_idx.items():
                    if key in t_l:
                        idx = i
                        break

        if idx is None:
            return None

        target_meta = self.movies_meta[idx]
        sims = cosine_similarity(self.vectors[idx], self.vectors).flatten()
        # Sort descending, skip self (idx)
        top_indices = np.argsort(sims)[::-1]

        recs = []
        target_tokens = target_meta["token_set"]
        for cand_idx in top_indices:
            if cand_idx == idx:
                continue
            cand_meta = self.movies_meta[int(cand_idx)]
            score = float(sims[cand_idx])
            if score <= 0 and recs:
                break
            # Find meaningful shared tags (prefer highlights/genres/names)
            shared_candidates = [
                t for t in cand_meta["highlights"] if t in target_tokens
            ]
            if not shared_candidates:
                common = sorted(
                    target_tokens.intersection(cand_meta["token_set"]),
                    key=len,
                    reverse=True,
                )
                shared_candidates = [w for w in common if w.isalpha()][:5]

            recs.append(
                self.serialize_movie(
                    cand_meta,
                    score=score,
                    shared=shared_candidates[:5],
                )
            )
            if len(recs) >= k:
                break

        return {
            "movie": self.serialize_movie(target_meta),
            "recommendations": recs,
        }

    def discover(self) -> dict:
        featured_titles = [
            "Avatar",
            "Inception",
            "The Dark Knight",
            "Interstellar",
            "The Avengers",
            "Spirited Away",
            "The Matrix",
            "Guardians of the Galaxy",
            "Parasite",
            "Pulp Fiction",
            "Iron Man",
            "Toy Story",
        ]
        featured = []
        for t in featured_titles:
            idx = self.title_to_idx.get(t.lower())
            if idx is not None:
                featured.append(self.serialize_movie(self.movies_meta[idx]))

        # Genre spotlight rows
        genres_sorted = sorted(
            self.genre_counts.items(), key=lambda x: x[1], reverse=True
        )
        return {
            "total_movies": len(self.movies_meta),
            "featured": featured,
            "genres": [{"name": g, "count": c} for g, c in genres_sorted],
        }

    def random_movie(self, genre: str = "") -> dict:
        pool = self.movies_meta
        if genre and genre != "All":
            pool = [m for m in self.movies_meta if genre in m["genres"]]
        if not pool:
            pool = self.movies_meta
        return self.serialize_movie(random.choice(pool))


def resolve_poster_url(movie_id: int) -> str | None:
    """Resolve a poster using public metadata; an API key is optional."""
    if movie_id in POSTER_CACHE:
        return POSTER_CACHE[movie_id]

    if TMDB_API_KEY or TMDB_ACCESS_TOKEN:
        headers = {"User-Agent": "CineMatch/1.0 poster resolver"}
        if TMDB_ACCESS_TOKEN:
            headers["Authorization"] = f"Bearer {TMDB_ACCESS_TOKEN}"
        query = f"?api_key={TMDB_API_KEY}" if TMDB_API_KEY and not TMDB_ACCESS_TOKEN else ""
        api_request = urllib.request.Request(
            f"https://api.themoviedb.org/3/movie/{movie_id}{query}",
            headers=headers,
        )
        try:
            with urllib.request.urlopen(api_request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
            poster_path = payload.get("poster_path")
            poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else None
            POSTER_CACHE[movie_id] = poster_url
            return poster_url
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    # Keyless lookup via IMDb's public suggestion endpoint. This returns the
    # canonical Amazon/IMDb CDN image directly and is more reliable than HTML
    # page scraping.
    title = ENGINE.movies_meta[ENGINE.id_to_idx[movie_id]]["title"]
    clean_title = title.strip().lower()
    if clean_title:
        first_char = clean_title[0] if clean_title[0].isalnum() else "x"
        suggestion_request = urllib.request.Request(
            "https://v3.sg.media-imdb.com/suggestion/"
            f"{first_char}/{quote(clean_title)}.json",
            headers=POSTER_HEADERS,
        )
        try:
            with urllib.request.urlopen(suggestion_request, timeout=4) as response:
                items = json.loads(response.read().decode("utf-8")).get("d", [])
            candidates = [
                item for item in items
                if item.get("qid") in {"movie", "tvMovie", "video"}
                and item.get("i", {}).get("imageUrl")
            ]
            candidates += [
                item for item in items
                if item.get("i", {}).get("imageUrl") and item not in candidates
            ]
            if candidates:
                poster_url = candidates[0]["i"]["imageUrl"]
                if "._V1_" in poster_url and poster_url.endswith(".jpg"):
                    poster_url = (
                        poster_url.split("._V1_")[0]
                        + "._V1_QL75_UX400_CR0,0,400,600_.jpg"
                    )
                POSTER_CACHE[movie_id] = poster_url
                return poster_url
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    request = urllib.request.Request(
        f"https://www.themoviedb.org/movie/{movie_id}",
        headers={"User-Agent": "CineMatch/1.0 poster resolver"},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            page = response.read().decode("utf-8", errors="ignore")
    except (OSError, ValueError):
        POSTER_CACHE[movie_id] = None
        return None

    matches = re.findall(
        r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)',
        page,
        flags=re.IGNORECASE,
    )
    if not matches:
        matches = re.findall(
            r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image["\']',
            page,
            flags=re.IGNORECASE,
        )

    poster_url = html.unescape(matches[0]) if matches else None
    if poster_url and "image.tmdb.org" in poster_url:
        poster_url = poster_url.replace("/w1280/", "/w500/")
    else:
        poster_url = None

    # Wikipedia's public summary endpoint provides keyless page thumbnails for
    # many well-known films and avoids making TMDB credentials a requirement.
    if not poster_url:
        title = ENGINE.movies_meta[ENGINE.id_to_idx[movie_id]]["title"]
        wikipedia_request = urllib.request.Request(
            "https://en.wikipedia.org/api/rest_v1/page/summary/"
            + quote(title.replace(" ", "_"), safe=""),
            headers={"User-Agent": "CineMatch/1.0 poster resolver"},
        )
        try:
            with urllib.request.urlopen(wikipedia_request, timeout=4) as response:
                summary = json.loads(response.read().decode("utf-8"))
            thumbnail = summary.get("thumbnail", {})
            source = thumbnail.get("source") if isinstance(thumbnail, dict) else None
            if source and source.startswith("https://upload.wikimedia.org/"):
                poster_url = source
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    # Last no-key fallback: IMDb exposes the canonical poster in OpenGraph
    # metadata and is useful when TMDB blocks unauthenticated page requests.
    if not poster_url:
        title = ENGINE.movies_meta[ENGINE.id_to_idx[movie_id]]["title"]
        search_request = urllib.request.Request(
            f"https://www.imdb.com/find/?q={quote(title)}&s=tt&ttype=ft",
            headers={"User-Agent": "CineMatch/1.0 poster resolver"},
        )
        try:
            with urllib.request.urlopen(search_request, timeout=5) as response:
                search_page = response.read().decode("utf-8", errors="ignore")
            imdb_ids = list(dict.fromkeys(re.findall(r"/title/(tt\d+)", search_page)))
            for imdb_id in imdb_ids[:3]:
                title_request = urllib.request.Request(
                    f"https://www.imdb.com/title/{imdb_id}/",
                    headers={"User-Agent": "CineMatch/1.0 poster resolver"},
                )
                with urllib.request.urlopen(title_request, timeout=5) as response:
                    title_page = response.read().decode("utf-8", errors="ignore")
                image_matches = re.findall(
                    r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)',
                    title_page,
                    flags=re.IGNORECASE,
                )
                if image_matches and "m.media-amazon.com" in image_matches[0]:
                    poster_url = html.unescape(image_matches[0])
                    break
        except (OSError, ValueError):
            pass

    POSTER_CACHE[movie_id] = poster_url
    return poster_url


print(f"Loading recommender engine from {MOVIES_PKL_PATH}...")
ENGINE = RecommenderEngine(MOVIES_PKL_PATH)
print(f"Loaded {len(ENGINE.movies_meta)} movies successfully.")


class RequestHandler(BaseHTTPRequestHandler):
    def _origin(self):
        request_origin = self.headers.get("Origin", "")
        return request_origin if request_origin in ALLOWED_ORIGINS else next(iter(ALLOWED_ORIGINS), "")

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", self._origin())
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", self._origin())
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if parsed.path == "/api/health":
            self._send_json(
                {
                    "status": "ok",
                    "movies_count": len(ENGINE.movies_meta),
                    "model": "CountVectorizer(max_features=5000) + CosineSimilarity",
                }
            )
            return

        if parsed.path == "/api/discover":
            self._send_json(ENGINE.discover())
            return

        if parsed.path == "/api/random":
            genre = params.get("genre", [""])[0]
            self._send_json(ENGINE.random_movie(genre=genre))
            return

        if parsed.path == "/api/poster":
            movie_id_raw = params.get("movie_id", [None])[0]
            try:
                movie_id = int(movie_id_raw) if movie_id_raw else None
            except ValueError:
                movie_id = None
            if movie_id not in ENGINE.id_to_idx:
                self._send_json({"error": "Movie not found"}, status=404)
                return
            poster_url = resolve_poster_url(movie_id)
            if not poster_url:
                self._send_json({"error": "Poster not available"}, status=404)
                return
            self.send_response(302)
            self.send_header("Location", poster_url)
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            return

        if parsed.path == "/api/movies":
            q = params.get("q", [""])[0]
            genre = params.get("genre", [""])[0]
            try:
                limit = max(1, min(100, int(params.get("limit", ["24"])[0])))
                offset = max(0, int(params.get("offset", ["0"])[0]))
            except ValueError:
                limit, offset = 24, 0
            self._send_json(ENGINE.search(query=q, genre=genre, limit=limit, offset=offset))
            return

        if parsed.path == "/api/recommend":
            title = params.get("title", [None])[0]
            movie_id_raw = params.get("movie_id", [None])[0]
            try:
                movie_id = int(movie_id_raw) if movie_id_raw else None
            except ValueError:
                movie_id = None
            try:
                k = max(1, min(30, int(params.get("k", ["12"])[0])))
            except ValueError:
                k = 12

            result = ENGINE.recommend(title=title, movie_id=movie_id, k=k)
            if result is None:
                self._send_json({"error": "Movie not found"}, status=404)
            else:
                self._send_json(result)
            return

        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format, *args):
        # Keep console clean
        pass


def main():
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), RequestHandler)
    print(f"Movie Recommender API running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

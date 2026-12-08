"""Join KION films to TMDB metadata and cache verified poster thumbnails."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from threading import local
from time import sleep
import unicodedata

from PIL import Image
import pyarrow.parquet as pq
import requests


ROOT = Path(__file__).resolve().parent
POSTER = re.compile(r"/[A-Za-z0-9]+\.(?:jpg|png|webp)\Z", re.I)
CDN = "https://image.tmdb.org/t/p/w342"
THREAD = local()
STOP_WORDS = set("about after again against along another around becomes before between could during family first found friends goes himself herself himself life little lives looking loves married meets movie never people place returns school small story their there these things three through together tries trying until wants where which while whose world would years young".split())
TRAILING_ARTICLE = re.compile(r"^(.+),\s*(the|an|a)$", re.I)
ALIAS_REGIONS = {b"RU", b"SU", b"US", b"GB", b"XWW", b"CA", b"AU", b"CN", b"HK", b"DE", b"FR", b"ES", b"IT", b"JP", b"KR", b"\x5cN"}


def title_key(text):
    if not isinstance(text, str):
        return ""
    article = TRAILING_ARTICLE.fullmatch(text.strip())
    if article:
        text = f"{article[2]} {article[1]}"
    # Case, accents and punctuation vary between the two source catalogs.
    text = unicodedata.normalize("NFKD", text.casefold().replace("&", " and "))
    return "".join(c for c in text if c.isalnum())


def plot_words(text):
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"[^\W\d_]{4,}", text.casefold())) - STOP_WORDS


def imdb_aliases(path, keys):
    aliases = defaultdict(set)
    if not path.is_file():
        return aliases
    with gzip.open(path, "rb") as stream:
        next(stream)
        for line in stream:
            item, _, title, region, *_ = line.split(b"\t", 5)
            if region in ALIAS_REGIONS:
                key = title_key(title.decode("utf-8"))
                if key in keys:
                    aliases[item.decode("ascii")].add(key)
    return aliases


def shortlist(catalog, russian_titles, tmdb_files, alias_path):
    keys = {key for movie in catalog for key in
            (title_key(movie["original_title"]), title_key(movie["kion_title_en"]),
             russian_titles.get(movie["item_id"])) if key}
    aliases = imdb_aliases(alias_path, keys)
    print(f"IMDb title aliases found for {len(aliases):,} source IDs", flush=True)
    index = defaultdict(dict)
    columns = ["id", "title", "original_title", "release_date", "imdb_id", "poster_path", "overview"]
    for source_rank, path in enumerate(tmdb_files):
        for batch in pq.ParquetFile(path).iter_batches(columns=columns):
            for row in batch.to_pylist():
                date = row["release_date"]
                if not date or not date[:4].isdigit():
                    continue
                year = int(date[:4])
                primary = {title_key(row["title"]), title_key(row["original_title"])}
                row["source_rank"] = source_rank
                for key in (primary | aliases.get(row["imdb_id"], set())) & keys:
                    index[key, year].setdefault(row["id"], row)
    return index


def match_film(movie, index, russian):
    year = movie["release_year"]
    original = title_key(movie["original_title"])
    english = title_key(movie["kion_title_en"])
    if not year or not (original or english or russian):
        return None, "missing_title_or_year"
    year = int(year)
    plot = plot_words(movie["synopsis_kion_en"])
    matches = []
    for candidate_year in (year, year - 1, year + 1):
        candidates = {}
        for key in {original, english, russian} - {"", None}:
            for item_id, row in index.get((key, candidate_year), {}).items():
                if item_id not in candidates or row["source_rank"] < candidates[item_id]["source_rank"]:
                    candidates[item_id] = row
        for row in candidates.values():
            original_tmdb = title_key(row["original_title"])
            canonical = {original_tmdb, title_key(row["title"])}
            orig_match = bool(original and original == original_tmdb)
            direct_match = bool(canonical & ({original, english, russian} - {"", None}))
            other = plot_words(row["overview"])
            overlap = len(plot & other)
            similarity = overlap / max(1, min(len(plot), len(other)))
            corroborated = overlap >= 4 and similarity >= .22
            if candidate_year != year and not (orig_match or corroborated):
                continue
            evidence = (int(orig_match) * 4 + int(corroborated) * 3 + int(direct_match) * 2 +
                        int(candidate_year == year) * 2)
            matches.append((evidence, similarity, candidate_year, direct_match, corroborated, row))
    if not matches:
        return None, "no_title_year_match"
    matches.sort(key=lambda match: (-match[0], -match[1], match[-1]["source_rank"], match[-1]["id"]))
    evidence, similarity, matched_year, direct_match, corroborated, best = matches[0]
    second = next((candidate for candidate in matches[1:] if candidate[-1]["id"] != best["id"]), None)
    if second and evidence == second[0] and not (corroborated and similarity - second[1] >= .12):
        return None, "ambiguous_match"
    if not best["poster_path"] or not POSTER.fullmatch(best["poster_path"]):
        return None, "matched_movie_without_poster"
    if matched_year != year:
        rule = "adjacent_year_original_title_or_plot"
    else:
        rule = "direct_title_and_year" if direct_match else "imdb_alias_and_year"
    return best, rule


def image_details(data):
    with Image.open(BytesIO(data)) as image:
        image.load()
        if image.format not in {"JPEG", "PNG", "WEBP"} or image.width < 100 or image.height <= image.width:
            raise ValueError("Expected a decodable portrait poster.")
        return {"poster_width": image.width, "poster_height": image.height,
                "poster_sha256": hashlib.sha256(data).hexdigest()}


def cache_poster(job):
    item_id, url, existing = job
    destination = ROOT / "posters" / f"{item_id}-{Path(url).name}"
    if destination.is_file():
        try:
            return {"poster_path": str(destination.relative_to(ROOT)), **image_details(destination.read_bytes())}
        except (OSError, ValueError):
            pass
    if existing:
        data = existing.read_bytes()
    else:
        if not hasattr(THREAD, "session"):
            THREAD.session = requests.Session()
        for retry in range(3):
            try:
                with THREAD.session.get(url, timeout=(8, 15), stream=True) as response:
                    if response.status_code in (403, 404):
                        return {"poster_status": f"cdn_http_{response.status_code}"}
                    if response.status_code == 429:
                        delay = response.headers.get("Retry-After", "")
                        sleep(min(60, int(delay)) if delay.isdecimal() else 5 * (retry + 1))
                        continue
                    response.raise_for_status()
                    content = bytearray()
                    for block in response.iter_content(64_000):
                        content.extend(block)
                        if len(content) > 2_000_000:
                            return {"poster_status": "poster_too_large"}
                    data = bytes(content)
                break
            except (requests.RequestException, OSError):
                sleep(retry + 1)
        else:
            return {"poster_status": "cdn_unavailable"}
    try:
        details = image_details(data)
    except (OSError, ValueError):
        return {"poster_status": "invalid_image"}
    temporary = destination.with_suffix(".part")
    temporary.write_bytes(data)
    temporary.replace(destination)
    return {"poster_path": str(destination.relative_to(ROOT)), **details}


def save_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-only", action="store_true", help="Rebuild and inspect candidate matches.")
    parser.add_argument("--workers", default=8, type=int, choices=range(1, 13))
    args = parser.parse_args()
    source = ROOT / "movies.json"
    source_bytes = source.read_bytes()
    catalog = json.loads(source_bytes)
    fingerprint = hashlib.sha256(source_bytes).hexdigest()
    assert fingerprint == json.loads((ROOT / "split_counts.json").read_text())["catalog_sha256"]
    snapshot = sorted((ROOT / "sources").glob("tmdb-*.parquet"), key=lambda path: ("-v11-" not in path.name, path.name))
    if not snapshot:
        parser.error("TMDB Parquet snapshot missing from sources/")
    project_data = ROOT.parents[1] / "data"
    existing = {movie["item_id"]: movie for movie in json.loads((project_data / "movies.json").read_text())}
    reviewed = {int(key): row for key, row in json.loads((ROOT / "poster_overrides.json").read_text()).items()}
    assert set(reviewed).issubset({movie["item_id"] for movie in catalog})
    with (ROOT / "sources" / "kion_items_ru.csv").open(encoding="utf-8-sig", newline="") as stream:
        russian_titles = {int(row["item_id"]): title_key(row["title"]) for row in csv.DictReader(stream)}
    index = shortlist(catalog, russian_titles, snapshot, ROOT / "sources" / "imdb_title_akas.tsv.gz")
    entries = []
    pilot_decisions = Counter()
    jobs = []
    for movie in catalog:
        item_id = movie["item_id"]
        match, reason = match_film(movie, index, russian_titles.get(item_id))
        local_poster = None
        if item_id in existing:
            pilot = existing[item_id]
            pilot_decisions["agree" if match and pilot["tmdb_id"] == match["id"] else
                            "different" if match else "unmatched"] += 1
            local_poster = project_data / pilot["poster_path"]
            assert hashlib.sha256(local_poster.read_bytes()).hexdigest() == pilot["poster_sha256"]
            title = {"title_zh": pilot["title_zh"], "synopsis_zh": pilot["synopsis_zh"]}
            url, tmdb_id, imdb_id = pilot["poster_url"], pilot["tmdb_id"], pilot["imdb_id"]
            reason = "verified_existing_project_poster"
        elif item_id in reviewed:
            tmdb_id, imdb_id, poster, evidence = reviewed[item_id]
            assert POSTER.fullmatch(poster)
            url = CDN + poster
            title = {"poster_match_evidence": evidence}
            reason = "reviewed_title_and_plot"
        else:
            title = {}
            url = CDN + match["poster_path"] if match else None
            tmdb_id = match["id"] if match else None
            imdb_id = match["imdb_id"] if match else None
        row = {**movie, **title, "tmdb_id": tmdb_id, "imdb_id": imdb_id,
               "poster_url": url, "poster_match": reason,
               "poster_path": "posters/unavailable.svg",
               "poster_status": "candidate" if url else reason}
        entries.append(row)
        if url:
            jobs.append((row, (item_id, url, local_poster)))
    print("Matching", dict(Counter(row["poster_match"] for row in entries)), "verified pilot comparison", dict(pilot_decisions), flush=True)
    if args.map_only:
        save_json(ROOT / "poster_candidates.json", entries)
        return
    posters = ROOT / "posters"
    posters.mkdir(exist_ok=True)
    (posters / "unavailable.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="342" height="513" viewBox="0 0 342 513">'
        '<rect width="342" height="513" fill="#20242d"/><text x="171" y="262" text-anchor="middle" '
        'fill="#e1e5eb" font-family="sans-serif" font-size="22">暂无海报</text></svg>\n', encoding="utf-8")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, ((row, _), result) in enumerate(zip(jobs, pool.map(cache_poster, (job for _, job in jobs))), 1):
            row.update(result)
            if "poster_width" in result:
                row["poster_status"] = "local_poster"
            if i % 500 == 0:
                print(f"Verified {i:,}/{len(jobs):,} poster candidates", flush=True)
    assert len({row["item_id"] for row in entries}) == len(entries) == len(catalog)
    assert source.read_bytes() == source_bytes
    assert all((ROOT / row["poster_path"]).is_file() for row in entries)
    statuses = dict(Counter(row["poster_status"] for row in entries))
    viewed_items = pq.ParquetDataset(ROOT / "watch_all.parquet").read(columns=["item_id"])["item_id"]
    view_counts = {row["values"]: row["counts"] for row in viewed_items.value_counts().to_pylist()}
    assert set(view_counts) == {row["item_id"] for row in entries}
    covered_views = sum(view_counts[row["item_id"]] for row in entries if row["poster_status"] == "local_poster")
    save_json(ROOT / "movies_with_posters.json", entries)
    save_json(ROOT / "poster_coverage.json", {
        "kion_catalog_sha256": fingerprint,
        "movie_count": len(entries),
        "poster_status_counts": statuses,
        "real_local_posters": statuses.get("local_poster", 0),
        "watch_rows_with_real_poster": covered_views,
        "total_watch_rows": len(viewed_items),
        "pilot_match_check": dict(pilot_decisions),
        "sources": {"kion": "https://github.com/irsafilo/KION_DATASET",
                    "tmdb_snapshot": "https://huggingface.co/datasets/ada-datadruids/full_tmdb_movies_dataset",
                    "tmdb_secondary_snapshot": "https://huggingface.co/datasets/DataForGood/observatoire_des_imaginaires_movies",
                    "imdb_aliases": "https://developer.imdb.com/non-commercial-datasets/",
                    "cdn": "https://developer.themoviedb.org/docs/image-basics"},
    })
    print("Verified catalog", statuses, flush=True)


if __name__ == "__main__":
    main()

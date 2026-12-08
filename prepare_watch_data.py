"""Prepare KION viewing tables for the fixed catalog or all observed films."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE_SHA256 = 'fddc5b2215bfff49bcfa21e464441f1fc6dc30f8f4afe41d3f23bf3fc45f3542'
MEMBER = 'data_en/interactions.csv'
NAMESPACE = 'kion-movie-pilot-v1'
TRAIN_END = pd.Timestamp('2021-07-23')
VALIDATION_END = pd.Timestamp('2021-08-07')
GROUPS = ('train', 'validation', 'test')
SCHEMA = pa.schema([
    ('user_id', pa.int32()), ('item_id', pa.int32()), ('last_watch_dt', pa.date32()),
    ('total_dur', pa.int32()), ('watched_pct', pa.float64()), ('watch_ge_80', pa.bool_()),
])


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def user_group(uid):
    hashed = hashlib.sha256(f'{NAMESPACE}:{uid}'.encode('ascii')).digest()
    bucket = int.from_bytes(hashed[:8], 'big') % 100
    if bucket < 70:
        return 'train'
    if bucket < 85:
        return 'validation'
    return 'test'


def summarize(rows):
    dates = rows['last_watch_dt']
    positive = int(rows['watch_ge_80'].sum())
    return {
        'rows': len(rows), 'users': int(rows['user_id'].nunique()),
        'movies': int(rows['item_id'].nunique()), 'watch_ge_80': positive,
        'watch_lt_80': len(rows) - positive,
        'first_date': dates.min().date().isoformat(), 'last_date': dates.max().date().isoformat(),
    }


def write_table(path, rows):
    values = rows[SCHEMA.names].copy()
    values['last_watch_dt'] = values['last_watch_dt'].dt.date
    table = pa.Table.from_pandas(values, schema=SCHEMA, preserve_index=False)
    pq.write_table(
        table,
        path,
        compression='zstd',
        compression_level=12,
        use_dictionary=['item_id', 'watched_pct', 'watch_ge_80'],
        column_encoding={'last_watch_dt': 'DELTA_BINARY_PACKED', 'user_id': 'DELTA_BINARY_PACKED'},
    )


def full_film_catalog(metadata, observed_ids):
    selected = metadata.loc[metadata["item_id"].isin(observed_ids)].sort_values("item_id")
    movies = []
    for film in selected.itertuples(index=False):
        genres = [genre.strip() for genre in film.genres.split(",") if genre.strip()] if pd.notna(film.genres) else []
        movies.append({
            "item_id": int(film.item_id),
            "kion_title_en": film.title if pd.notna(film.title) else None,
            "original_title": film.title_orig if pd.notna(film.title_orig) else None,
            "release_year": int(film.release_year) if pd.notna(film.release_year) else None,
            "synopsis_kion_en": film.description if pd.notna(film.description) else None,
            "kion_genres_en": genres,
            "audit_primary_genre_en": genres[0] if genres else "unknown",
        })
    return movies


def prepare(archive, output, *, all_films=False):
    if digest(archive) != SOURCE_SHA256:
        raise ValueError('Source ZIP SHA-256 differs from the audited KION data_en.zip.')
    catalog_path = output / 'movies.json'
    dtypes = {'user_id': 'int32', 'item_id': 'int32', 'total_dur': 'int32', 'watched_pct': 'float64'}
    coverage = None
    with ZipFile(archive) as source:
        if all_films:
            metadata = pd.read_csv(source.open('data_en/items_en.csv'), usecols=[
                'item_id', 'content_type', 'title', 'title_orig', 'release_year', 'genres', 'description',
            ])
            types = metadata.set_index('item_id', verify_integrity=True)['content_type']
            item_ids = set(types.index[types.eq('film')])
            coverage = {
                'mode': 'all_observed_kion_films',
                'metadata_films': len(item_ids),
                'source_rows_by_content_type': {},
            }
        else:
            catalog = json.loads(catalog_path.read_text())
            item_ids = {x['item_id'] for x in catalog}
            if not catalog or len(catalog) != len(item_ids):
                raise ValueError('Movie catalog must contain unique item IDs and cannot be empty.')

        matches = []
        with source.open(MEMBER) as stream:
            for chunk in pd.read_csv(stream, chunksize=350_000, dtype=dtypes):
                if coverage is not None:
                    totals = coverage['source_rows_by_content_type']
                    for kind, count in chunk['item_id'].map(types).fillna('unclassified').value_counts().items():
                        totals[kind] = totals.get(kind, 0) + int(count)
                matches.append(chunk.loc[chunk['item_id'].isin(item_ids)])
    rows = pd.concat(matches, ignore_index=True)
    rows['last_watch_dt'] = pd.to_datetime(rows['last_watch_dt'], format='%Y-%m-%d', errors='coerce')
    keep = rows['last_watch_dt'].notna() & rows['total_dur'].ge(0) & rows['watched_pct'].between(0, 100)
    excluded = int((~keep).sum())
    rows = rows[keep].sort_values(['last_watch_dt', 'user_id', 'item_id']).reset_index(drop=True)
    assert not rows.duplicated(['user_id', 'item_id']).any()
    observed_ids = set(rows['item_id'])
    if all_films:
        catalog_path.write_text(json.dumps(full_film_catalog(metadata, observed_ids), ensure_ascii=False, indent=2) + '\n',
                                encoding='utf-8')
    else:
        assert observed_ids == item_ids
    rows['watch_ge_80'] = rows['watched_pct'].ge(80)

    group_by_user = {int(u): user_group(int(u)) for u in rows['user_id'].unique()}
    user_band = rows['user_id'].map(group_by_user)
    date_band = pd.Series('test', index=rows.index)
    date_band.loc[rows['last_watch_dt'].lt(VALIDATION_END)] = 'validation'
    date_band.loc[rows['last_watch_dt'].lt(TRAIN_END)] = 'train'
    partitions = {g: rows[user_band.eq(g) & date_band.eq(g)] for g in GROUPS}
    histories = {
        'validation': rows[user_band.eq('validation') & rows['last_watch_dt'].lt(TRAIN_END)],
        'test': rows[user_band.eq('test') & rows['last_watch_dt'].lt(VALIDATION_END)],
    }
    split_users = {g: set(rows['user_id']) for g, rows in partitions.items()}
    for i, g in enumerate(GROUPS):
        assert all(not split_users[g] & split_users[h] for h in GROUPS[i + 1:])
        if not all_films:
            assert set(partitions[g]['item_id']) == item_ids
        if g in histories:
            assert histories[g]['last_watch_dt'].max() < partitions[g]['last_watch_dt'].min()
            assert not set(histories[g]['user_id']) & split_users['train']

    (output / 'splits').mkdir(exist_ok=True)
    full_dataset = output / 'watch_all.parquet'
    full_dataset.mkdir(exist_ok=True)
    midpoint = len(rows) // 2
    write_table(full_dataset / 'part-01.parquet', rows.iloc[:midpoint])
    write_table(full_dataset / 'part-02.parquet', rows.iloc[midpoint:])
    for g, part in partitions.items():
        write_table(output / 'splits' / f'{g}.parquet', part)
    for g, hist in histories.items():
        write_table(output / 'splits' / f'{g}_history.parquet', hist)

    off_diagonal = int(user_band.ne(date_band).sum())
    history_size = sum(len(x) for x in histories.values())
    assert len(rows) == sum(len(x) for x in partitions.values()) + off_diagonal
    matrix = pd.crosstab(user_band, date_band).reindex(index=GROUPS, columns=GROUPS, fill_value=0)
    summary = {
        'catalog_sha256': digest(catalog_path), 'source_zip_sha256': SOURCE_SHA256,
        'definition': {'label': 'watched_pct >= 80', 'user_hash_namespace': NAMESPACE,
                       'user_hash_bands': {'train': [0, 69], 'validation': [70, 84], 'test': [85, 99]},
                       'validation_start': TRAIN_END.date().isoformat(), 'test_start': VALIDATION_END.date().isoformat()},
        'all': summarize(rows), 'invalid_rows_excluded': excluded,
        'splits': {g: summarize(part) for g, part in partitions.items()},
        'histories': {g: {**summarize(hist), 'scored_users_with_history': len(set(hist['user_id']) & split_users[g])}
                      for g, hist in histories.items()},
        'user_group_counts_before_date_filter': {g: list(group_by_user.values()).count(g) for g in GROUPS},
        'counts_by_user_group_and_date': matrix.to_dict(orient='index'),
        'outside_supervised_splits': off_diagonal,
        'earlier_history_rows_within_outside_splits': history_size,
        'other_rows_kept_in_watch_all_only': off_diagonal - history_size,
        'split_user_intersections': {'train_validation': 0, 'train_test': 0, 'validation_test': 0},
    }
    if coverage is not None:
        summary['coverage'] = coverage
    (output / 'split_counts.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    return summary


def prepare_all_films(archive, output):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory for full KION data: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.kion-films-') as temp:
        staging = Path(temp) / 'dataset'
        staging.mkdir()
        summary = prepare(archive, staging, all_films=True)
        staging.rename(output)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--all-films', action='store_true', help='Include all observed KION film items in a new directory')
    args = parser.parse_args()
    entry_point = prepare_all_films if args.all_films else prepare
    print(json.dumps(entry_point(args.archive, args.output), ensure_ascii=False, indent=2))

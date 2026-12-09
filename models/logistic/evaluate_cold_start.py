"""Reproduce the 40-film cold-start proxy audit; this is not an online A/B test."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

GENRES = ('动作', '科幻', '动画', '奇幻', '喜剧', '剧情', '悬疑', '惊悚')
ALIASES = {
    'action': '动作', 'militants': '动作', 'militant': '动作',
    'science fiction': '科幻', 'fiction': '科幻',
    'animation': '动画', 'cartoons': '动画', 'cartoon': '动画', 'anime': '动画',
    'western cartoons': '动画', 'russian cartoons': '动画', 'animated': '动画',
    'fantasy': '奇幻', 'comedy': '喜剧', 'comedies': '喜剧',
    'drama': '剧情', 'dramas': '剧情',
    'detective': '悬疑', 'detectives': '悬疑', 'mystery': '悬疑',
    'thriller': '惊悚', 'thrillers': '惊悚',
}
METHODS = ('popular', 'legacy_rule', 'tag_popularity', 'tag_coverage')


def rank(movies, preferences, method):
    """Mirror the explicit-preference UI rules, using train-only movie statistics."""
    preferred = set(preferences)
    if method == 'legacy_rule':
        def key(movie):
            relevance = 1 if movie['genre'] in preferred else .65 if preferred.intersection(movie['tags']) else 0
            return (-min(.99, movie['completed'] / movie['count'] + .13 * relevance), -movie['count'], movie['id'])
    else:
        def key(movie):
            matches = method != 'popular' and bool(preferred.intersection(movie['tags']))
            return (-int(matches), -movie['count'], movie['id'])
    base = sorted(movies, key=key)
    if method != 'tag_coverage':
        return base
    picked = []
    for genre in GENRES:
        if genre not in preferred or any(genre in movie['tags'] for movie in picked):
            continue
        match = next((movie for movie in base if genre in movie['tags'] and movie not in picked), None)
        if match is not None and len(picked) < 6:
            picked.append(match)
    return picked + [movie for movie in base if movie not in picked]


def bootstrap(values, seed=20261207, repetitions=3000):
    """Paired user bootstrap; values columns retain each user's metric contribution."""
    rng = np.random.default_rng(seed)
    means = np.empty((repetitions, values.shape[1]))
    for i in range(repetitions):
        means[i] = values[rng.integers(len(values), size=len(values))].mean(axis=0)
    return np.quantile(means, [.025, .975], axis=0).T.tolist()


def proxy_preferences(history, catalog):
    tags = {int(movie['item_id']): set(ALIASES[g] for g in movie['kion_genres_en'] if g in ALIASES)
            for movie in catalog}
    tallies = {}
    for row in history.loc[history.watch_ge_80].itertuples(index=False):
        genres = tags[row.item_id]
        if not genres:
            continue
        tally = tallies.setdefault(int(row.user_id), Counter())
        for genre in genres:
            tally[genre] += 1 / len(genres)
    return {uid: sorted(tally, key=lambda genre: (-tally[genre], GENRES.index(genre)))[:2]
            for uid, tally in tallies.items()}


def evaluate_split(root, split, movies, full_catalog, train_users):
    history = pd.read_parquet(root / 'artifacts/kion_all_films/splits' / f'{split}_history.parquet')
    target = pd.read_parquet(root / 'data/splits' / f'{split}.parquet')
    cutoff = pd.Timestamp('2021-07-23' if split == 'validation' else '2021-08-07').date()
    assert history.last_watch_dt.max() < cutoff <= target.last_watch_dt.min()
    assert not train_users.intersection(history.user_id) and not train_users.intersection(target.user_id)
    ids = {movie['id'] for movie in movies}
    previous_catalog_users = set(history.loc[history.item_id.isin(ids), 'user_id'])
    eligible_users = set(target.user_id) - previous_catalog_users
    prior = history.loc[history.user_id.isin(eligible_users) & ~history.item_id.isin(ids)]
    choices = proxy_preferences(prior, full_catalog)
    selected = target.loc[target.user_id.isin(choices)]
    positives = selected.loc[selected.watch_ge_80].groupby('user_id').item_id.agg(set)
    assert len(positives) > 0
    values = []
    matches = {method: [] for method in METHODS}
    covered = {method: [] for method in METHODS}
    for uid in sorted(choices):
        prefs = choices[uid]
        for method in METHODS:
            top = rank(movies, prefs, method)[:6]
            matches[method].append(sum(bool(set(prefs).intersection(movie['tags'])) for movie in top) / 6)
            covered[method].append(sum(any(tag in movie['tags'] for movie in top) for tag in prefs) / len(prefs))
    for uid, relevant in positives.items():
        row = []
        for method in METHODS:
            top = [movie['id'] for movie in rank(movies, choices[int(uid)], method)[:6]]
            hits = len(set(top).intersection(relevant))
            ideal = sum(1 / np.log2(i + 2) for i in range(min(6, len(relevant))))
            ndcg = sum(1 / np.log2(i + 2) for i, item in enumerate(top) if item in relevant) / ideal
            row.extend((hits / len(relevant), float(hits > 0), ndcg, hits, len(relevant)))
        values.append(row)
    values = np.asarray(values).reshape(len(positives), len(METHODS), 5)
    scores = {}
    for i, method in enumerate(METHODS):
        mean = values[:, i, :3].mean(axis=0)
        delta = values[:, i, :3] - values[:, 0, :3]
        scores[method] = {
            'user_recall_at_6': float(mean[0]), 'user_hit_at_6': float(mean[1]), 'user_ndcg_at_6': float(mean[2]),
            'positive_record_recall_at_6': float(values[:, i, 3].sum() / values[:, i, 4].sum()),
            'user_metric_delta_vs_popular': dict(zip(('recall_at_6', 'hit_at_6', 'ndcg_at_6'), delta.mean(axis=0).tolist())),
            'paired_user_bootstrap_95ci_vs_popular': dict(zip(('recall_at_6', 'hit_at_6', 'ndcg_at_6'), bootstrap(delta))),
            'mean_first_6_tag_match_fraction_all_proxy_users': float(np.mean(matches[method])),
            'mean_selected_tag_coverage_all_proxy_users': float(np.mean(covered[method])),
        }
        legacy_delta = values[:, i, :3] - values[:, METHODS.index('legacy_rule'), :3]
        scores[method]['user_metric_delta_vs_legacy'] = dict(zip(
            ('recall_at_6', 'hit_at_6', 'ndcg_at_6'), legacy_delta.mean(axis=0).tolist()))
        scores[method]['paired_user_bootstrap_95ci_vs_legacy'] = dict(zip(
            ('recall_at_6', 'hit_at_6', 'ndcg_at_6'), bootstrap(legacy_delta)))
    return {
        'cutoff': str(cutoff), 'target_users': int(target.user_id.nunique()),
        'users_without_prior_candidate_history': len(eligible_users),
        'users_with_mappable_proxy_preferences': len(choices),
        'future_observed_records': len(selected), 'future_positive_records': int(selected.watch_ge_80.sum()),
        'users_with_future_positives_used_for_ranking_metrics': len(positives),
        'methods': scores,
    }


def preference_checks(movies):
    """Exhaust all 255 nonempty selections, including candidate-shortage cases."""
    results = {}
    for method in METHODS:
        full_match_cases = 0
        coverage_cases = 0
        for size in range(1, len(GENRES) + 1):
            for prefs in combinations(GENRES, size):
                ranked = rank(movies, prefs, method)
                assert len(ranked) == len(movies) == len({movie['id'] for movie in ranked})
                top = ranked[:6]
                possible = min(6, sum(bool(set(prefs).intersection(movie['tags'])) for movie in movies))
                actual = sum(bool(set(prefs).intersection(movie['tags'])) for movie in top)
                full_match_cases += actual == possible
                coverage_cases += all(any(tag in movie['tags'] for movie in top) for tag in prefs)
        results[method] = {'selections': 255, 'max_possible_tag_match_cases': full_match_cases,
                           'all_selected_tags_covered_cases': coverage_cases}
    assert results['tag_coverage']['max_possible_tag_match_cases'] == 255
    assert results['tag_coverage']['all_selected_tags_covered_cases'] == 255
    return results


def audit(root):
    html = (root / 'frontend/demo.html').read_text(encoding='utf-8')
    movies = json.loads(re.search(r'<script type="application/json" id="dataset">(.*?)</script>', html, re.S)[1])['movies']
    full_catalog_path = root / 'artifacts/kion_all_films/movies.json'
    full_catalog = json.loads(full_catalog_path.read_text(encoding='utf-8'))
    train = pd.read_parquet(root / 'data/splits/train.parquet')
    statistics = train.groupby('item_id').watch_ge_80.agg(['count', 'sum'])
    for movie in movies:
        assert movie['count'] == statistics.loc[movie['id'], 'count']
        assert movie['completed'] == statistics.loc[movie['id'], 'sum']
    # The full-catalog training users must also be disjoint from evaluation users.
    all_train = pd.read_parquet(root / 'artifacts/kion_all_films/splits/train.parquet', columns=['user_id'])
    train_users = set(all_train.user_id)
    output = {
        'protocol': {
            'candidate_count': len(movies), 'k': 6, 'label': 'observed watched_pct >= 80',
            'population': 'Users with no candidate-catalog history before the split cutoff and at least one mapped completed off-catalog film.',
            'preferences': 'Up to two tags from strictly earlier completed off-catalog films; each film contributes total mass 1 across its mapped tags. Ties use fixed UI genre order.',
            'ranking_metrics': 'Macro user Recall/Hit/NDCG over users with at least one future observed positive in the 40-film candidate set. Also report positive-record recall.',
            'statistics': 'Movie popularity and completion rates use training rows only. No parameter is chosen from validation or test outcomes.',
            'uncertainty': '3000 paired user bootstrap resamples, seed 20261207. Pointwise intervals have no multiple-comparison correction and describe this logged-data proxy only.',
            'limitations': ['Proxy tags are not user-declared interests.', 'Logged observations have exposure/selection bias; unobserved films are not known negatives.', 'Candidate-restricted metrics do not measure catalog-wide retrieval, online completion lift, or satisfaction.', 'No parameter search was performed; both splits are reported for audit, not model selection.'],
            'full_catalog_sha256': hashlib.sha256(full_catalog_path.read_bytes()).hexdigest(),
        },
        'preference_selection_checks': preference_checks(movies),
    }
    for split in ('validation', 'test'):
        output[split] = evaluate_split(root, split, movies, full_catalog, train_users)
    validation_users = set(pd.read_parquet(root / 'data/splits/validation.parquet', columns=['user_id']).user_id)
    test_users = set(pd.read_parquet(root / 'data/splits/test.parquet', columns=['user_id']).user_id)
    assert not validation_users.intersection(test_users)
    output['checks_passed'] = ['History dates strictly precede evaluation.', 'Train, validation and test users are disjoint.', 'UI popularity/completion counts equal train-only counts.', 'All rankers return exactly 40 unique candidates for all 255 nonempty selections.']
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, default=Path('artifacts/audit/cold_start.json'))
    args = parser.parse_args()
    result = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(args.output.resolve())

"""Make small, human-readable tables from the recorded per-run CSV files."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summary_tables(results):
    histories = pd.concat([pd.read_csv(path) for path in sorted(results.glob('acquisition_*.csv'))], ignore_index=True)
    queries = pd.concat([pd.read_csv(path) for path in sorted(results.glob('queries_*.csv'))], ignore_index=True)
    final_budget = {'MNIST': 500, 'XOR': 200}
    start_budget = {'MNIST': 100, 'XOR': 50}
    first_round = {'MNIST': 50, 'XOR': 12}
    keys = ['dataset', 'seed', 'rule', 'batch']
    summary_keys = ['dataset', 'rule', 'batch']
    for (dataset, seed, rule, batch), group in queries.groupby(keys):
        assert len(group) == final_budget[dataset] - start_budget[dataset]
        assert group.pool_index.is_unique
        assert group.groupby('labels_before').size().max() == batch
    end = histories[histories.labels == histories.dataset.map(final_budget)]
    assert end.groupby(summary_keys).seed.nunique().eq(4).all()
    end = end.groupby(summary_keys, as_index=False).agg(
        accuracy=('acc', 'mean'), nll=('nll', 'mean'), subgroup_recall=('subgroup', 'mean'))
    # On XOR the subgroup contains the upper-right quadrant; report accuracy there.
    end = end.rename(columns={'subgroup_recall': 'subgroup_accuracy_or_recall'})
    first = queries[queries.labels_before < queries.dataset.map(start_budget) + queries.dataset.map(first_round)]
    first = first.groupby(keys).in_region.sum().groupby(summary_keys).mean().rename('subgroup_queries_in_first_round').reset_index()
    early = histories[histories.labels == histories.dataset.map(start_budget) + histories.dataset.map(first_round)]
    early = early.groupby(summary_keys).subgroup.mean().rename('subgroup_accuracy_or_recall_after_first_round').reset_index()
    end = end.merge(first, on=summary_keys).merge(early, on=summary_keys)
    scores = pd.concat([pd.read_csv(path) for path in sorted(results.glob('*_scores.csv'))], ignore_index=True)
    risk = scores.groupby(['dataset', 'rule'], as_index=False).agg(
        seeds=('seed', 'nunique'), risk80=('risk80', 'mean'), aurc=('aurc', 'mean'),
        full_error=('full_error', 'mean'), certified_per_1000=('certified_per_1000', 'mean'))
    thresholds = pd.concat([pd.read_csv(path) for path in sorted(results.glob('*_thresholds.csv'))])
    best = thresholds.groupby(['dataset', 'rule', 'seed'])[['upper', 'risk']].min().reset_index()
    bounds = best.groupby(['dataset', 'rule'], as_index=False).agg(
        min_best_bound=('upper', 'min'), max_best_bound=('upper', 'max'),
        min_hindsight_error=('risk', 'min'), max_hindsight_error=('risk', 'max'))
    exchange = pd.concat([pd.read_csv(results / f'{d}_swaps.csv') for d in scores.dataset.unique()])
    np.testing.assert_array_equal(exchange.n_same + exchange.n_swap, exchange.denominator)
    exchange['gap_pp'] = 100 * (exchange.err_bald_only - exchange.err_mc_only) / exchange.denominator
    exchanges = exchange.groupby('dataset', as_index=False)[['n_swap', 'err_bald_only', 'err_mc_only', 'gap_pp']].mean()
    bootstrap = pd.read_csv(results / 'case_bootstrap.csv')
    exchanges = exchanges.merge(bootstrap, on='dataset')
    np.testing.assert_allclose(exchanges.gap_pp, exchanges.delta_pp)
    others = pd.read_csv(results / 'xor_mask_control.csv').groupby('masks', as_index=False)[['oracle20', 'near_axis20', 'risk80', 'error_AUROC']].mean()
    oracle = pd.read_csv(results / 'oracle.csv')
    np.testing.assert_allclose(oracle[['Squared bias', 'Dataset variance', 'Fit variance']].sum(axis=1), oracle['Excess Brier'], atol=1e-12)
    return {'acquisition': end, 'risk': risk, 'bounds': bounds, 'exchanges': exchanges.drop(columns='delta_pp'),
            'xor_masks': others, 'brier': oracle, 'maps': pd.read_csv(results / 'map_summary.csv')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--out', type=Path, default=Path('tables'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in summary_tables(args.results).items():
        table.to_csv(args.out / f'{name}.csv', index=False)

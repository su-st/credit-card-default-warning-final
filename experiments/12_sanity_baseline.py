"""L1-only dummy, PR-AUC and fixed-fold label-permutation sanity checks.

Run: python experiments/12_sanity_baseline.py
No dotenv, final-test, model export or customer-level output. Model definitions
come from model_freeze, folds and OOF from protocol, weights from each fit.
"""
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

from src import model_freeze as mf, protocol as p
from src.git_state import git_dirty
from src.registry import IntegrityError, Registry, content_hash, file_hash

RULES_ID = 'g2a-20261116'
MODEL_KEYS = ('LR0', 'DT0', 'LR1', 'M1-NS')
SHUFFLE_SEEDS = tuple(range(42, 47))


class PermutedTargetModel:
    """Only remap fit labels, retaining protocol's original-y fold allocation."""
    def __init__(self, factory, labels):
        self.model = factory()
        self.labels = labels

    def fit(self, X, y):
        if not X.index.equals(y.index):
            raise IntegrityError('Fold X/y IDs differ')
        # The existing XGBoost estimator calculates weights from these labels.
        self.model.fit(X, self.labels.loc[X.index])
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def metric_row(y, scores, *, classification=False):
    p._aligned(y, scores)
    result = dict(auc=float(roc_auc_score(y, scores)),
                  pr_auc=float(average_precision_score(y, scores)))
    if classification:
        # Dummy strategies return 0/1 scores, matching their default predict().
        if not scores.isin([0., 1.]).all():
            raise IntegrityError('Dummy class decision requires binary scores')
        pred = scores.ge(.5).astype(int)
        result.update(accuracy=float(accuracy_score(y, pred)),
                      f1=float(f1_score(y, pred, pos_label=1, zero_division=0)))
    return result


def analyze(frame, rules, *, progress=None):
    """Return only aggregate rows and hash/configuration evidence, no predictions."""
    y = frame['default']
    p._labels(y)
    configs = mf.configurations(rules)
    folds, seed = rules.cv['n_splits'], rules.cv['random_state']
    if (folds, seed, rules.cv['shuffle']) != (5, 42, True):
        raise IntegrityError('Expected the frozen five stratified folds with seed 42')
    rows, evidence = [], {}
    features = {}
    for key in MODEL_KEYS:
        features[key] = mf.features(frame, configs[key], rules.rules_freeze_id)[0]
    reference_hash = None

    def oof(key, factory, X, labels, definition, *, shuffled=False):
        nonlocal reference_hash
        score = p.oof_predict(factory, X, y, folds=folds, seed=seed)
        if reference_hash is None:
            reference_hash = score.attrs['folds_hash']
        if score.attrs['folds_hash'] != reference_hash:
            raise IntegrityError('All checks must keep the same original L1 fold allocation')
        definition = dict(definition, columns=X.columns.tolist(), labels_hash=content_hash(labels.tolist()))
        model_id = 'oof-' + key.lower().replace('_', '-').replace(' ', '-') + '-' + content_hash(definition)[:12]
        evidence[key] = dict(model_id=model_id, definition=definition, folds_hash=reference_hash,
                             fold_sources=score.attrs['fold_sources'], shuffled=shuffled)
        if progress:
            progress(key)
        return score, model_id

    for strategy in ('most_frequent', 'stratified'):
        key = 'dummy-' + strategy
        params: dict[str, str | int] = {'strategy': strategy}
        if strategy == 'stratified':
            params['random_state'] = 42
        factory = lambda params=params: DummyClassifier(**params)
        score, model_id = oof(key, factory, features['M1-NS'], y,
                              {'algorithm': 'DummyClassifier', 'params': params})
        rows.append(dict(section='dummy', model_key=key, model_id=model_id,
                         **metric_row(y, score, classification=True)))
    for key in MODEL_KEYS:
        factory = lambda key=key: mf.model_factory(configs[key], rules.rules_freeze_id)
        score, model_id = oof(key, factory, features[key], y, configs[key])
        rows.append(dict(section='oof', model_key=key, model_id=model_id, **metric_row(y, score)))
    for shuffle_seed in SHUFFLE_SEEDS:
        labels = y.sample(frac=1, random_state=shuffle_seed).set_axis(y.index)
        key = f'M1-NS-shuffle-{shuffle_seed}'
        base_factory = lambda: mf.model_factory(configs['M1-NS'], rules.rules_freeze_id)
        factory = lambda labels=labels: PermutedTargetModel(base_factory, labels)
        score, model_id = oof(key, factory, features['M1-NS'], labels,
                              dict(configs['M1-NS'], shuffle_seed=shuffle_seed), shuffled=True)
        rows.append(dict(section='shuffle', model_key='M1-NS', model_id=model_id,
                         shuffle_seed=shuffle_seed, **metric_row(labels, score)))
    shuffled = pd.DataFrame([row for row in rows if row['section'] == 'shuffle'])
    rows.append(dict(section='shuffle_summary', model_key='M1-NS', n_repeats=len(SHUFFLE_SEEDS),
                     auc=float(shuffled.auc.mean()), auc_std=float(shuffled.auc.std(ddof=1)),
                     pr_auc=float(shuffled.pr_auc.mean()), pr_auc_std=float(shuffled.pr_auc.std(ddof=1))))
    rows.append(dict(section='prevalence', model_key='positive_fraction', pr_auc=float(y.mean())))
    table = pd.DataFrame(rows)
    table['positive_fraction'] = float(y.mean())
    table['n_customers'] = len(y)
    table['n_defaults'] = int(y.sum())
    # No threshold/list policy is selected or borrowed for a score-only analysis.
    table['policy_id'] = None
    return table, dict(model_definitions=evidence, folds_hash=reference_hash,
                       model_identity_kind='OOF ensemble definition/labels hash, not a serialized full-fit model',
                       classification_rule='DummyClassifier default class decision (binary score >= 0.5)',
                       pr_auc_definition='average_precision_score', std_ddof=1,
                       folds_policy='Original L1 labels define fixed folds, only fit/evaluation labels are permuted')


def main():
    if git_dirty(ROOT):
        raise RuntimeError('Commit program changes before executing the diagnostic')
    registry = Registry(ROOT)
    rules = p.load_rules(RULES_ID)
    frame = p.dev_data()
    if frame.attrs.get('level') != 'L1' or len(frame) != 24000:
        raise IntegrityError('Only the 24000-row L1 training split is permitted')
    expected = rules.pay_categorical['l1_verification']
    data_hash = file_hash(p.DATA_DIR/'default_of_credit_card_clients.csv')
    if data_hash != expected['data_sha256'] or content_hash(frame.index.tolist()) != expected['training_ids_hash']:
        raise IntegrityError('L1 data/IDs differ from frozen training provenance')
    run = registry.start_summary('L1 sanity baseline and label-permutation checks', rules_freeze_id=RULES_ID)
    try:
        run.update(experiment='12_sanity_baseline', script='experiments/12_sanity_baseline.py',
                   script_sha256=file_hash(__file__), data_sha256=data_hash,
                   training_ids_hash=content_hash(frame.index.tolist()),
                   parameters=dict(folds=rules.cv, shuffle_seeds=SHUFFLE_SEEDS, std_ddof=1),
                   data_scope='Only L1 training data, no L2, final_test or dotenv')
        start = perf_counter()
        table, evidence = analyze(frame, rules, progress=lambda key: print('Completed', key, flush=True))
        run.save_csv('sanity_summary', table)
        run.update(**evidence, wall_seconds=perf_counter()-start,
                   summary_artifacts={'sanity_summary.csv': file_hash(run.result_path/'sanity_summary.csv')})
        run.finish()
    except Exception as exc:
        run.fail(type(exc).__name__)
        raise
    print('RUN_ID', run.run_id)
    print(table.to_string(index=False))
    return run


if __name__ == '__main__':
    main()

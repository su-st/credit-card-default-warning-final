"""All sanity diagnostics use artificial L1 data and temporary registries."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import protocol as p
from src.models import FitWeightedXGBClassifier
from src.registry import Registry, IntegrityError, content_hash, file_hash, read_json, write_json
from test_model_freeze import sandbox


def module():
    spec = importlib.util.spec_from_file_location('sanity_baseline',
        Path(__file__).parents[1]/'experiments/12_sanity_baseline.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_import_cannot_read_dotenv_or_any_data(monkeypatch):
    import dotenv
    def forbidden(*a, **k):
        raise AssertionError('Unexpected data or dotenv access')
    for name in ('dev_data', 'final_test', 'outer_splits', '_full_data'):
        monkeypatch.setattr(p, name, forbidden)
    monkeypatch.setattr(dotenv, 'load_dotenv', forbidden)
    module()


def test_average_precision_and_dummy_positive_f1():
    m = module()
    y = pd.Series([0,1,1,0], index=[10,20,30,40])
    scores = pd.Series([.1,.4,.35,.8], index=y.index)
    assert m.metric_row(y,scores)['pr_auc'] == pytest.approx(7/12)
    result = m.metric_row(y,pd.Series(0.,index=y.index),classification=True)
    assert result == dict(auc=.5,pr_auc=.5,accuracy=.5,f1=0.)
    with pytest.raises(ValueError):
        m.metric_row(y,scores.iloc[::-1])


def test_all_models_same_folds_permutation_fit_weights_and_summary_only(sandbox, monkeypatch):
    root,frame,_ = sandbox
    m = module()
    rules = p.load_rules('synthetic-rules')
    fits = []
    real_fit = FitWeightedXGBClassifier.fit
    def fit(self,X,y,**kwargs):
        result = real_fit(self,X,y,**kwargs)
        fits.append((y.index.copy(), y.copy(), self.get_params()['scale_pos_weight']))
        return result
    monkeypatch.setattr(FitWeightedXGBClassifier,'fit',fit)
    table,evidence = m.analyze(frame,rules)
    assert len(table) == 13
    most = table.loc[table.model_key.eq('dummy-most_frequent')].iloc[0]
    assert most.auc == .5 and most.pr_auc == pytest.approx(frame.default.mean())
    assert most.accuracy == pytest.approx(1-frame.default.mean()) and most.f1 == 0
    assert set(table.loc[table.section.eq('oof'),'model_key']) == set(m.MODEL_KEYS)
    assert len({v['folds_hash'] for v in evidence['model_definitions'].values()}) == 1
    original = evidence['model_definitions']['M1-NS']
    assert len(original['definition']['columns']) == 19
    assert len(evidence['model_definitions']['LR1']['definition']['columns']) == 33
    assert original['definition']['params'] == rules.dev_base['params']
    assert len(fits) == 30  # M1-NS plus five permutations, five fits each.
    original_y = frame.default
    for index,(ids,labels,weight) in enumerate(fits):
        permutation = index//5
        expected = original_y if permutation == 0 else original_y.sample(
            frac=1,random_state=m.SHUFFLE_SEEDS[permutation-1]).set_axis(original_y.index)
        pd.testing.assert_series_equal(labels,expected.loc[ids])
        assert weight == pytest.approx((labels==0).sum()/(labels==1).sum())
    for offset in range(5):
        assert all(fits[offset][0].equals(fits[i*5+offset][0]) for i in range(1,6))
    individual = table.loc[table.section.eq('shuffle')]
    mean = table.loc[table.section.eq('shuffle_summary')].iloc[0]
    assert mean.auc == pytest.approx(individual.auc.mean())
    assert mean.auc_std == pytest.approx(individual.auc.std(ddof=1))
    assert mean.pr_auc_std == pytest.approx(individual.pr_auc.std(ddof=1))
    assert table.policy_id.isna().all()
    assert not {'customer_id','oof_score','risk_score','prediction'} & set(table.columns)
    assert not (root/'outputs/models').exists()


def test_summary_registry_lifecycle_and_checksum(sandbox, monkeypatch):
    import src.registry as registry_module
    root,_,_ = sandbox
    monkeypatch.setattr(registry_module, '_execution_metadata', lambda root: dict(
        git_commit='synthetic',git_dirty=False,python='synthetic',packages={'pytest':'synthetic'}))
    registry = Registry(root)
    run = registry.start_summary('synthetic sanity',rules_freeze_id='synthetic-rules')
    run.save_csv('sanity_summary',pd.DataFrame([dict(model_id='oof-synthetic',auc=.5)]))
    with pytest.raises(IntegrityError,match='aggregate CSV'):
        run.finish()
    run.update(summary_artifacts={'sanity_summary.csv':file_hash(run.result_path/'sanity_summary.csv')})
    run.finish()
    loaded = registry.load_run(run.run_id)['run']
    assert loaded['status']=='complete' and loaded['record_kind']=='summary'
    assert 'model_id' not in loaded and 'policy_id' not in loaded
    assert sorted(p.name for p in run.result_path.iterdir())==['run.json','sanity_summary.csv']
    with pytest.raises(IntegrityError):
        run.update(description='overwrite')
    (run.result_path/'sanity_summary.csv').write_text('tampered')
    with pytest.raises(IntegrityError,match='checksum'):
        registry.load_run(run.run_id)


def test_summary_cannot_impersonate_model_or_other_level(sandbox, monkeypatch):
    import src.registry as registry_module
    root,_,_ = sandbox
    monkeypatch.setattr(registry_module, '_execution_metadata', lambda root: dict(git_dirty=False))
    registry = Registry(root)
    run = registry.start_summary('test',rules_freeze_id='synthetic-rules')
    meta=read_json(run.path/'run.json')
    for key,value in [('model_id','fake'),('model_path','fake'),('policy_id','fake'),('level','L2')]:
        write_json(run.path/'run.json',dict(meta,**{key:value}),exclusive=False)
        with pytest.raises(IntegrityError):
            registry.load_run(run.run_id,allow_running=True)

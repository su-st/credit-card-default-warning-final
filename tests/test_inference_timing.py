"""C10 tests never access customer data, dotenv, TAIDE or LINE."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def module():
    path = Path(__file__).parents[1] / 'experiments/11_inference_timing.py'
    spec = importlib.util.spec_from_file_location('inference_timing', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_import_has_no_configuration_or_network_side_effects(monkeypatch):
    import dotenv
    import requests
    def forbidden(*args, **kwargs):
        raise AssertionError('Unexpected configuration or network access')
    monkeypatch.setattr(dotenv, 'load_dotenv', forbidden)
    monkeypatch.setattr(requests, 'get', forbidden)
    module()


def test_measure_counts_scope_privacy_and_fallbacks(monkeypatch, capsys):
    timing = module()
    calls = []
    batches = []
    def predict(frame):
        calls.append(len(frame))
        if len(frame) > 1:
            batches.append(frame.index.tolist())
        return np.tile([.2, .8], (len(frame), 1))
    X = pd.DataFrame({'artificial_feature': np.arange(24000)}, index=np.arange(1, 24001))
    sampled = X.sample(n=100, random_state=42)
    predictions = pd.DataFrame(dict(risk_score=.8, risk_rank=np.arange(1, 6001), in_list=1,
        factor_1='fake', factor_2='', factor_3=''), index=np.arange(30001, 36001))
    taide_customers = predictions.sample(n=100, random_state=42).iloc[:20]
    generated = []
    def generate(kind, facts):
        assert kind == 'explain'
        generated.append(facts['customer_id'])
        print('SENSITIVE FAKE DRAFT')
        return {'how': '固定句型' if len(generated) == 2 else 'TAIDE'}
    monkeypatch.setattr(timing, 'residency', lambda explain: {'resident': True})
    table, before, after = timing.measure(SimpleNamespace(predict_proba=predict), X, sampled,
                                         taide_customers, SimpleNamespace(generate=generate))
    assert calls == [1]*510 + [6000]
    assert batches == [X.index[:6000].tolist()]
    assert generated == taide_customers.index.tolist()
    assert set(generated).isdisjoint(sampled.index)
    assert table.data_level.tolist() == ['L1', 'L1', 'L2', 'L2', 'L2']
    assert table.model_timing_data_note.eq(timing.MODEL_DATA_NOTE).all()
    assert table.n_calls.tolist() == [500, 1, 1, 19, 20]
    assert table.fallback_count.tolist() == [0, 0, 0, 1, 1]
    assert table.unit.tolist() == ['ms', 'ms', 's', 's', 's']
    assert not {'customer_id', 'risk_score', 'text', 'raw', 'facts'} & set(table.columns)
    assert 'SENSITIVE FAKE DRAFT' not in capsys.readouterr().out
    assert before == after == {'resident': True}


def test_c10_source_audit_exception_is_limited_to_timing_entry(tmp_path):
    from src.protocol import audit_sources
    (tmp_path/'src').mkdir()
    experiments = tmp_path/'experiments'
    experiments.mkdir()
    source = 'from dotenv import load_dotenv\nload_dotenv()\n'
    entry = experiments/'11_inference_timing.py'
    entry.write_text(source)
    assert audit_sources(tmp_path) == []
    (experiments/'other.py').write_text(source)
    findings = audit_sources(tmp_path)
    assert len(findings) == 1
    assert findings[0]['file'] == 'experiments/other.py'
    for loader in ('final_test', 'outer_splits'):
        entry.write_text(f'from src.protocol import {loader}\n{loader}("id")\n')
        assert any(row['file'].endswith('11_inference_timing.py') for row in audit_sources(tmp_path))


def test_prepare_inputs_uses_l1_and_existing_handoff_only(monkeypatch):
    timing = module()
    frame = pd.DataFrame({'feature': np.arange(24000)}, index=np.arange(1, 24001))
    frame.attrs['level'] = 'L1'
    handoff = pd.DataFrame(dict(customer_id=np.arange(24001, 30001), risk_score=.8,
        risk_rank=np.arange(1, 6001), in_list=1, factor_1='fake', factor_2='', factor_3='',
        actual_default=1))
    bundle = dict(run={'rules_freeze_id': 'rules'}, predictions=handoff,
                  model_record={'training_ids_hash': timing.content_hash(frame.index.tolist()), 'columns': ['feature']})
    monkeypatch.setattr(timing.p, 'dev_data', lambda: frame)
    monkeypatch.setattr(timing.p, 'final_test', lambda *a: (_ for _ in ()).throw(AssertionError('test access')))
    monkeypatch.setattr(timing.model_freeze, 'features', lambda f, *a: (f.copy(), ['feature']))
    X, sampled, taide = timing.prepare_inputs(bundle, {'configuration': {}})
    pd.testing.assert_frame_equal(X, frame)
    pd.testing.assert_frame_equal(sampled, frame.sort_index().sample(n=100, random_state=42))
    assert set(taide.index).isdisjoint(sampled.index)
    assert 'actual_default' not in taide
    expected = handoff.set_index('customer_id').sort_index().sample(n=100, random_state=42).iloc[:20]
    pd.testing.assert_frame_equal(taide, expected.loc[:, taide.columns])
    bundle['model_record']['training_ids_hash'] = 'wrong'
    import pytest
    with pytest.raises(timing.IntegrityError, match='training IDs'):
        timing.prepare_inputs(bundle, {'configuration': {}})

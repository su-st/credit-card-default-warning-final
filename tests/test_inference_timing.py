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
    def predict(frame):
        calls.append(len(frame))
        return np.tile([.2, .8], (len(frame), 1))
    X = pd.DataFrame({'artificial_feature': np.arange(6000)}, index=np.arange(1, 6001))
    sampled = X.sample(n=100, random_state=42)
    predictions = pd.DataFrame(dict(risk_score=.8, risk_rank=X.index, in_list=1,
        factor_1='fake', factor_2='', factor_3=''), index=X.index)
    generated = []
    def generate(kind, facts):
        assert kind == 'explain'
        generated.append(facts['customer_id'])
        print('SENSITIVE FAKE DRAFT')
        return {'how': '固定句型' if len(generated) == 2 else 'TAIDE'}
    monkeypatch.setattr(timing, 'residency', lambda explain: {'resident': True})
    table, before, after = timing.measure(SimpleNamespace(predict_proba=predict), X, sampled,
                                         predictions, SimpleNamespace(generate=generate))
    assert calls == [1]*510 + [6000]
    assert generated == sampled.index[:20].tolist()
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
    source = 'from dotenv import load_dotenv\nfrom src.protocol import final_test\nload_dotenv()\nfinal_test("approved")\n'
    (experiments/'11_inference_timing.py').write_text(source)
    assert audit_sources(tmp_path) == []
    (experiments/'other.py').write_text(source)
    findings = audit_sources(tmp_path)
    assert len(findings) == 2
    assert {row['file'] for row in findings} == {'experiments/other.py'}
    (experiments/'11_inference_timing.py').write_text('from src.protocol import outer_splits\nouter_splits("id")\n')
    assert any(row['file'].endswith('11_inference_timing.py') for row in audit_sources(tmp_path))

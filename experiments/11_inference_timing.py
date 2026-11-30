"""C10: frozen platform model and TAIDE end-to-end inference latency.

Run from the project root: python experiments/11_inference_timing.py
Loads dotenv like app/main.py, with existing process environment taking priority.
Never calls LINE. Only aggregate timings and nonsecret provenance are persisted.
Model timing uses L1 training data only, no raw test data loader is called.
TAIDE uses the existing verified platform L2 handoff only.
The first of 20 TAIDE calls is reported separately, without forcing an unload.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import requests

from src import model_freeze, protocol as p
from src.git_state import git_dirty
from src.registry import IntegrityError, Registry, content_hash, file_hash, write_json

PLATFORM_RUN_ID = '20261122-144512-34512c5d87a3'
MODEL_ID = 'xgb-tuned-m1-ns-s42train-541e2b285da6'
MODEL_DATA_NOTE = '推論時間與資料內容無關，故使用訓練集，未讀取測試集'
DATA_SCOPE = dict(model_timing_level='L1', taide_input_level='L2',
                  model_timing_data_note=MODEL_DATA_NOTE,
                  data_access='Model timings use L1 only; TAIDE reads the existing verified L2 handoff, not raw test data')
PARAMETERS = dict(warmup_calls=10, sample_size=100, repeats_per_customer=5,
                  random_state=42, taide_calls=20,
                  clock='perf_counter_ns', p95_method='numpy.percentile linear',
                  sample_order='sort L1 customer IDs then pandas.sample',
                  batch_source='first 6000 rows of L1 training split',
                  taide_sample='sort verified L2 handoff IDs, sample 100 with random_state=42, first 20',
                  cold_start_definition='First call, no forced unload; prior residency recorded',
                  model_scope='Pipeline.predict_proba on prepared rows, includes pipeline transformations; excludes loading, feature preparation and row extraction',
                  taide_scope='explain.generate including prompt, HTTP, parsing, quality check and fallback')


def summarize(component, phase, times, unit, fallbacks=0):
    """Aggregate only, never customer IDs, scores, drafts or individual latencies."""
    return dict(component=component, phase=phase, n_calls=len(times), unit=unit,
                median=float(np.median(times)), mean=float(np.mean(times)),
                p95=float(np.percentile(times, 95)), maximum=float(np.max(times)),
                fallback_count=int(fallbacks))


def command(args):
    """Run explicit hardware probes, retaining neither environment nor error text."""
    try:
        result = subprocess.run(args, capture_output=True, timeout=20)
        if result.returncode:
            return {'available': False, 'exit_code': result.returncode}
        raw = result.stdout
        return raw.decode('utf-16-le' if b'\x00' in raw else 'utf-8', errors='replace').strip()
    except Exception as exc:
        return {'available': False, 'error_type': type(exc).__name__}


def ollama_api(path, explain):
    try:
        response = requests.get(explain.OLLAMA_URL.rstrip('/') + path, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        raise RuntimeError('Ollama request failed: ' + type(exc).__name__) from None


def residency(explain):
    # Match privately, persist only booleans and memory amounts, never config values.
    models = ollama_api('/api/ps', explain).get('models', [])
    selected = [m for m in models if m.get('name', m.get('model')) in
                ('taide-8b', 'taide-8b:latest')]
    return dict(resident=bool(selected), gpu_used=any(m.get('size_vram', 0) > 0 for m in selected),
                size_vram_bytes=sum(m.get('size_vram', 0) for m in selected))


def hardware(model, ollama_version):
    import streamlit
    import xgboost

    cpu = Path('/proc/cpuinfo').read_text()
    memory = Path('/proc/meminfo').read_text()
    topology = json.loads(command(['lscpu', '-J']))['lscpu']
    fields = {row['field']: row['data'] for row in topology}
    windows = command([
        '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe', '-NoProfile', '-Command',
        '[pscustomobject]@{cpu=@(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);memory_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;gpu=@(Get-CimInstance Win32_VideoController | Select-Object Name)} | ConvertTo-Json -Depth 4'])
    if isinstance(windows, str):
        windows = json.loads(windows)
    estimator = model.steps[-1][1]
    if hasattr(estimator, 'estimator_'):
        estimator = estimator.estimator_
    runtime = json.loads(estimator.get_booster().save_config())['learner']['generic_param']
    return dict(
        cpu_model=next(line.split(':', 1)[1].strip() for line in cpu.splitlines() if line.startswith('model name')),
        logical_cpu_count=os.cpu_count(),
        physical_cpu_cores=int(fields['Core(s) per socket:']) * int(fields['Socket(s):']),
        wsl_memory_total_bytes=int(next(line.split()[1] for line in memory.splitlines() if line.startswith('MemTotal:'))) * 1024,
        windows_hardware=windows, os=platform.platform(),
        linux_distribution=platform.freedesktop_os_release().get('PRETTY_NAME'),
        wsl_version=command(['/mnt/c/Windows/System32/wsl.exe', '--version']),
        python=platform.python_version(), xgboost=xgboost.__version__, streamlit=streamlit.__version__,
        ollama_version=ollama_version,
        gpu_inventory=command(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader']),
        xgboost_runtime={key: runtime[key] for key in ('device', 'nthread', 'n_jobs') if key in runtime})


def measure(model, X, sampled, taide_customers, explain):
    rows = [sampled.iloc[[i]] for i in range(int(PARAMETERS['sample_size']))]
    for _ in range(int(PARAMETERS['warmup_calls'])):
        model.predict_proba(rows[0])[:, 1]
    durations = []
    for row in rows:
        for _ in range(int(PARAMETERS['repeats_per_customer'])):
            start = time.perf_counter_ns()
            score = model.predict_proba(row)[:, 1]
            durations.append((time.perf_counter_ns() - start) / 1e6)
            if not np.isfinite(score).all():
                raise IntegrityError('Nonfinite model prediction')
    start = time.perf_counter_ns()
    scores = model.predict_proba(X.iloc[:6000])[:, 1]
    batch_ms = (time.perf_counter_ns() - start) / 1e6
    if len(scores) != 6000 or not np.isfinite(scores).all():
        raise IntegrityError('Invalid L1 batch prediction')
    results = [summarize('M1-NS', 'single_customer_warm', durations, 'ms'),
               summarize('M1-NS', 'batch_6000', [batch_ms], 'ms')]
    before = residency(explain)
    print('Model timing complete. TAIDE resident before first call:', before['resident'], flush=True)
    times, fallbacks = [], []
    for number, (cid, customer) in enumerate(taide_customers.iterrows(), 1):
        facts = {key: customer[key] for key in ('risk_score', 'risk_rank', 'in_list', 'factor_1', 'factor_2', 'factor_3')}
        facts['customer_id'] = int(cid)
        # generate can print drafts or connection details. Never forward or save them.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            start = time.perf_counter_ns()
            answer = explain.generate('explain', facts)
            elapsed = (time.perf_counter_ns() - start) / 1e9
        if '呼叫失敗' in answer['how']:
            raise RuntimeError('TAIDE invocation failed; details suppressed')
        times.append(elapsed)
        fallbacks.append(answer['how'] != 'TAIDE')
        print(f'TAIDE completed {number}/20', flush=True)
    results.extend([
        summarize('TAIDE', 'first_call_cold_start', times[:1], 's', fallbacks[0]),
        summarize('TAIDE', 'subsequent_19_calls', times[1:], 's', sum(fallbacks[1:])),
        summarize('TAIDE', 'all_20_calls', times, 's', sum(fallbacks)),
    ])
    table = pd.DataFrame(results)
    table['data_level'] = np.where(table.component == 'M1-NS', 'L1', 'L2')
    table['model_timing_data_note'] = MODEL_DATA_NOTE
    return table, before, residency(explain)


def prepare_inputs(bundle, entry):
    """Model timings use only L1, TAIDE uses only already verified handoff facts."""
    frame = p.dev_data()
    record = bundle['model_record']
    if frame.attrs.get('level') != 'L1' or len(frame) != 24000:
        raise IntegrityError('Model timing requires the 24000-row L1 training split')
    if content_hash(frame.index.tolist()) != record['training_ids_hash']:
        raise IntegrityError('L1 training IDs differ from the frozen model')
    X, columns = model_freeze.features(frame, entry['configuration'], bundle['run']['rules_freeze_id'])
    if columns != record['columns'] or not X.index.equals(frame.index):
        raise IntegrityError('L1 feature or customer alignment mismatch')
    sampled = X.sort_index().sample(n=PARAMETERS['sample_size'], random_state=PARAMETERS['random_state'])
    handoff = bundle['predictions'].set_index('customer_id')
    if len(handoff) != 6000 or len(X.index.intersection(handoff.index)):
        raise IntegrityError('Training and platform handoff IDs must be disjoint')
    taide_customers = handoff.sort_index().sample(
        n=PARAMETERS['sample_size'], random_state=PARAMETERS['random_state']).iloc[:PARAMETERS['taide_calls']]
    taide_customers = taide_customers.loc[:, ['risk_score', 'risk_rank', 'in_list', 'factor_1', 'factor_2', 'factor_3']]
    return X, sampled, taide_customers


def main():
    # Same dotenv loading order and precedence as app/main.py. No LINE imports.
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    from llm import explain
    from app.data import load_platform_run

    started = time.perf_counter()
    if git_dirty(ROOT):
        raise RuntimeError('Commit all program changes before measuring')
    if explain.TAIDE_MODEL not in ('taide-8b', 'taide-8b:latest'):
        raise RuntimeError('Configured model does not match the authorized TAIDE model')
    tags = ollama_api('/api/tags', explain)
    if not any(m['name'] in ('taide-8b', 'taide-8b:latest') for m in tags['models']):
        raise RuntimeError('Authorized TAIDE model is unavailable')
    version = ollama_api('/api/version', explain)['version']
    registry = Registry(ROOT)
    bundle = load_platform_run(PLATFORM_RUN_ID)
    meta, record = bundle['run'], bundle['model_record']
    if record['model_id'] != MODEL_ID:
        raise IntegrityError('Unexpected platform model')
    model, _ = registry.load_model(record)
    _, entry, _, _ = registry.frozen_entry(meta['model_freeze_id'], 'platform-c')
    X, sampled, taide_customers = prepare_inputs(bundle, entry)
    environment = hardware(model, version)
    run = p.start_run('L2', 'C10 inference timing', model_freeze_id=meta['model_freeze_id'],
                      rules_freeze_id=meta['rules_freeze_id'], entry='platform-c')
    try:
        run.update(work_card='C10', platform_run_id=PLATFORM_RUN_ID, measurement_parameters=PARAMETERS,
                   measurement_script='experiments/11_inference_timing.py', measurement_script_sha256=file_hash(__file__),
                   source_predictions_sha256=meta['predictions_sha256'], sampled_ids_hash=content_hash(sampled.index.tolist()),
                   taide_sampled_ids_hash=content_hash(taide_customers.index.tolist()), **DATA_SCOPE)
        if run.meta['git_dirty']:
            raise RuntimeError('Measurement run must be clean')
        table, before, after = measure(model, X, sampled, taide_customers, explain)
        environment.update(run_id=run.run_id, model_id=MODEL_ID, policy_id=run.meta['policy_id'],
                           platform_run_id=PLATFORM_RUN_ID, git_commit=run.meta['git_commit'],
                           git_dirty=run.meta['git_dirty'], total_wall_seconds=time.perf_counter()-started,
                           taide_residency_before_first_call=before, taide_residency_after=after, **DATA_SCOPE)
        run.save_csv('inference_timing', table)
        write_json(run.result_path / 'environment.json', environment)
        run.update(environment_sha256=file_hash(run.result_path / 'environment.json'),
                   inference_timing_sha256=file_hash(run.result_path / 'inference_timing.csv'),
                   taide_residency_before_first_call=before, total_wall_seconds=environment['total_wall_seconds'])
        run.finish()
    except Exception as exc:
        # Exception text might contain a local endpoint. Persist only the class.
        run.fail(type(exc).__name__)
        raise RuntimeError('C10 measurement failed: ' + type(exc).__name__) from None
    print('RUN_ID', run.run_id)
    print(table.to_string(index=False))
    print('git_dirty:', run.meta['git_dirty'])
    print('TOTAL_SECONDS', environment['total_wall_seconds'])


if __name__ == '__main__':
    main()

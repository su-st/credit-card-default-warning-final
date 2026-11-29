"""Navigation presentation tests use the existing synthetic platform fixture."""
from unittest.mock import Mock

import pytest

from app import data
from app.views import customer
from navigation_helpers import navigate
from test_platform import app, isolated_settings
from test_registry import synthetic, registered, completed


def test_three_pages_and_mode_switch_preserve_shared_state(completed, monkeypatch):
    ui = app(completed, monkeypatch)
    assert not ui.exception
    assert ui.header[0].value == '每月風險名單'
    assert not ui.radio
    mode = ui.toggle(key='simulation_mode')
    assert mode.value is False and ui.session_state['mode'] == data.BACKTEST
    assert not ui.segmented_control and not ui.sidebar.children
    ui.session_state['shared_marker'] = {'retained': True}
    initial_context = ui.session_state['platform_context']
    navigate(ui, 'customer')
    assert not ui.exception and ui.header[0].value == '單一客戶查詢'
    # Generation is mocked, no TAIDE or notification service is called.
    generate = Mock(return_value={'text': '人工說明', 'raw': '人工說明', 'how': '測試', 'reason': ''})
    monkeypatch.setattr(customer.explain, 'generate', generate)
    next(b for b in ui.button if b.label == '產生說明').click().run()
    assert generate.call_count == 1
    assert 'customer_explanation' in ui.session_state
    navigate(ui, 'fairness')
    assert not ui.exception and ui.header[0].value == '公平性監控'
    assert ui.session_state['platform_context'] == initial_context
    assert ui.session_state['shared_marker'] == {'retained': True}
    assert 'customer_explanation' in ui.session_state
    ui.session_state['exp'] = 'old explanation'
    ui.session_state['msg'] = 'old message'
    ui.toggle(key='simulation_mode').set_value(True).run()
    assert not ui.exception
    assert not ui.metric and not ui.dataframe
    assert 'customer_explanation' not in ui.session_state
    assert 'exp' not in ui.session_state and 'msg' not in ui.session_state
    assert ui.session_state['shared_marker'] == {'retained': True}
    navigate(ui, 'customer')
    assert not ui.exception and ui.toggle(key='simulation_mode').value is True
    navigate(ui, '')  # The default navigation page is registered at the root URL.
    assert not ui.exception and ui.header[0].value == '每月風險名單'


@pytest.mark.parametrize('invalid', [None, 'invalid-mode'])
def test_empty_or_invalid_mode_recovers_backtest(completed, monkeypatch, invalid):
    ui = app(completed, monkeypatch)
    ui.session_state['mode'] = invalid
    ui.run()
    assert not ui.exception
    assert ui.toggle(key='simulation_mode').value is False
    assert any('歷史回測' in i.value for i in ui.info)


def test_toolbar_information_and_warning_outside(completed, monkeypatch):
    ui = app(completed, monkeypatch)
    assert not ui.exception
    assert not ui.sidebar.children
    panels = [p for p in ui.get('popover') if p.proto.popover.label == '模型與資料資訊']
    assert len(panels) == 1
    panel = panels[0]
    captions = ' '.join(c.value for c in panel.caption)
    for label in ['model_id', 'run_id', 'policy_id', '資料層級', '模式', '門檻', '規則', '名單上限']:
        assert label in captions
    assert not panel.warning
    assert ui.session_state['mode'] == data.BACKTEST
    assert any(w.value == '開發資料，非正式結果' for w in ui.warning)


def test_logo_is_text_only_and_has_required_fonts():
    from pathlib import Path
    from xml.etree import ElementTree as ET
    logo = Path(__file__).parents[1] / 'app/assets/logo.svg'
    root = ET.fromstring(logo.read_text())
    assert {e.tag.rsplit('}', 1)[-1] for e in root.iter()} == {'svg', 'text'}
    text = root.find('{http://www.w3.org/2000/svg}text')
    assert text is not None and text.text == '違約預警平台'
    assert text.attrib['font-family'] == "'Microsoft JhengHei', 'Noto Sans TC', sans-serif"
    assert text.attrib['font-weight'] == '700'


def test_style_injection_is_one_static_style_only(monkeypatch):
    from html.parser import HTMLParser
    from app import style
    outputs = []
    monkeypatch.setattr(style.st, 'html', lambda content: outputs.append(content))
    style.apply_platform_style()
    style.apply_platform_style()
    assert len(outputs) == 2 and outputs[0] == outputs[1]

    class Tags(HTMLParser):
        def __init__(self):
            super().__init__()
            self.starts, self.ends = [], []
        def handle_starttag(self, tag, attrs):
            self.starts.append((tag, attrs))
        def handle_endtag(self, tag):
            self.ends.append(tag)

    parser = Tags()
    parser.feed(outputs[0])
    assert parser.starts == [('style', [])] and parser.ends == ['style']
    for prohibited in ('<script', '@import', 'url(', 'synthetic-run', 'customer_id'):
        assert prohibited not in outputs[0].lower()
    assert 'font-size: 18px' in outputs[0] and 'font-size: 15px' in outputs[0]
    assert '.st-key-toolbar' in outputs[0]
    assert 'stSidebar' not in outputs[0]


def test_logo_color_contrast_in_both_default_themes():
    def luminance(rgb):
        linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb]
        return sum(v * w for v, w in zip(linear, (.2126, .7152, .0722)))
    def color(value):
        return tuple(int(value[i:i+2], 16) / 255 for i in (0, 2, 4))
    from pathlib import Path
    from xml.etree import ElementTree as ET
    root = ET.fromstring((Path(__file__).parents[1] / 'app/assets/logo.svg').read_text())
    foreground = root.find('{http://www.w3.org/2000/svg}text').attrib['fill'].lstrip('#')
    for background in ('ffffff', 'f8f8f7', '0e1117', '21201d'):
        a, b = sorted([luminance(color(foreground)), luminance(color(background))])
        assert (b + .05) / (a + .05) >= 3


def test_customer_drafts_survive_navigation_but_approval_does_not(completed, monkeypatch):
    from llm import templates
    ui = app(completed, monkeypatch)
    navigate(ui, 'customer')
    # Select a non-default customer from the synthetic handoff.
    frame = data.load_platform_run()['predictions']
    first, second = [int(x) for x in frame['customer_id'].iloc[:2]]
    ui.number_input(key='customer_id_input').set_value(second).run()
    safe = templates.care_message({})
    def generate(kind, facts):
        text = safe if kind == 'care' else '測試行員說明'
        return dict(text=text, raw=text, how='測試', reason='')
    monkeypatch.setattr(customer.explain, 'generate', generate)
    next(b for b in ui.button if b.label == '產生說明').click().run()
    next(b for b in ui.button if b.label == '產生訊息草稿').click().run()
    edited = safe + ' '
    ui.text_area(key='customer_message').set_value(edited).run()
    ui.checkbox(key='customer_confirmed').check().run()
    assert 'customer_approval' in ui.session_state
    for destination in ('', 'fairness'):
        navigate(ui, destination)
        navigate(ui, 'customer')
        assert not ui.exception
        assert ui.number_input(key='customer_id_input').value == second
        assert any(i.value == '測試行員說明' for i in ui.info)
        assert ui.text_area(key='customer_message').value == edited
        assert not ui.checkbox(key='customer_confirmed').value
        assert 'customer_approval' not in ui.session_state
        assert next(b for b in ui.button if b.label == '發送 LINE（測試帳號）').disabled
    ui.number_input(key='customer_id_input').set_value(first).run()
    assert not ui.exception
    assert not any(i.value == '測試行員說明' for i in ui.info)
    assert ui.text_area(key='customer_message').value == ''
    assert 'customer_care_generation' not in ui.session_state
    # Reset while away from the customer page so every durable customer key is removed.
    next(b for b in ui.button if b.label == '產生說明').click().run()
    next(b for b in ui.button if b.label == '產生訊息草稿').click().run()
    navigate(ui, '')
    ui.toggle(key='simulation_mode').set_value(True).run()
    for key in ('customer_selected_id', 'customer_id_input', 'customer_saved_message',
                'customer_explanation', 'customer_message', 'customer_care_generation',
                'customer_approval', 'customer_confirmed', 'customer_content_id'):
        assert key not in ui.session_state
    navigate(ui, 'customer')
    assert not ui.exception
    assert ui.number_input(key='customer_id_input').value == first
    assert ui.text_area(key='customer_message').value == ''
    assert not ui.checkbox(key='customer_confirmed').value
    assert 'customer_explanation' not in ui.session_state


def test_risk_score_help_on_customer_and_list(completed, monkeypatch):
    import json
    help_text = '風險分數用於排序，數值越高代表模型判斷的風險越高。它不是違約機率，例如分數 0.9 不代表有 90% 的機率會違約。'
    ui = app(completed, monkeypatch)
    for table in ui.dataframe:
        config = json.loads(table.proto.columns)
        assert config['風險分數']['help'] == help_text
        assert config['風險分數']['type_config']['format'] == '%.4f'
    navigate(ui, 'customer')
    metric = next(m for m in ui.metric if m.label == '風險分數')
    assert metric.proto.help == help_text
    assert any(c.value == '風險分數用於排序，不是違約機率。' for c in ui.caption)

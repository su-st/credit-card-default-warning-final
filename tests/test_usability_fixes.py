"""Usability changes use synthetic handoffs and mocked external services."""
import pandas as pd
import pytest

from app.views import risk_list
from navigation_helpers import navigate
from test_platform import app, isolated_settings
from test_registry import synthetic, registered, completed


@pytest.mark.parametrize('rows,expected', [([], None), ([0], 42), ([1], 7),
    ([-1], None), ([2], None), ([True], None), (['1'], None), ([0,1], None)])
def test_selected_customer_uses_original_position_not_index(rows, expected):
    frame = pd.DataFrame({'客戶 ID':[42,7]}, index=[99,3])
    assert risk_list._selected_customer_id(frame, {'selection':{'rows':rows}}) == expected


def test_selected_row_opens_customer_and_invalidates_stale_drafts(completed, monkeypatch):
    ui = app(completed, monkeypatch)
    assert not ui.exception
    assert not any(b.label == '查看這位客戶的詳細資料' for b in ui.button)
    assert any('上方導覽列切換頁面' in c.value for c in ui.caption)
    selected_id = int(ui.dataframe[0].value.iloc[1]['客戶 ID'])
    ui.session_state['customer_selected_id'] = -1
    ui.session_state['customer_id_input'] = -1
    ui.session_state['customer_content_id'] = -1
    ui.session_state['customer_explanation'] = (-1, {'text':'stale'})
    ui.session_state['customer_saved_message'] = 'stale message'
    ui.session_state['customer_approval'] = (-1,'stale message')
    show = risk_list._show
    # AppTest has no dataframe-selection setter. Inject only the event, keeping
    # the actual selectable dataframe and navigation running in Streamlit.
    def selected(frame, *, selectable=False):
        event = show(frame, selectable=selectable)
        return {'selection':{'rows':[1]}} if selectable else event
    monkeypatch.setattr(risk_list, '_show', selected)
    ui.run()
    assert not ui.exception
    assert int(ui.dataframe[0].value.iloc[1]['客戶 ID']) == selected_id
    next(b for b in ui.button if b.label == '查看這位客戶的詳細資料').click().run()
    assert not ui.exception
    assert ui.header[0].value == '單一客戶查詢'
    assert ui.number_input(key='customer_id_input').value == selected_id
    assert 'customer_explanation' not in ui.session_state
    assert ui.text_area(key='customer_message').value == ''
    assert not ui.checkbox(key='customer_confirmed').value
    assert 'customer_approval' not in ui.session_state


def test_simulation_hint_only_on_applicable_backtest_pages(completed, monkeypatch):
    ui = app(completed, monkeypatch)
    hint = '若要使用模擬資料，請開啟上方工具列的「新資料預警（模擬）」開關。'
    assert any(i.value == hint for i in ui.info)
    navigate(ui,'customer')
    assert any(i.value == hint for i in ui.info)
    navigate(ui,'fairness')
    assert not any(i.value == hint for i in ui.info)
    navigate(ui,'')
    ui.toggle(key='simulation_mode').set_value(True).run()
    assert not any(i.value == hint for i in ui.info)
    assert [m.label for m in ui.metric] == ['預警名單人數']
    navigate(ui,'customer')
    assert not any(i.value == hint for i in ui.info)
    assert any('未串接真實銀行系統' in w.value for w in ui.warning)

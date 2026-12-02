"""信用卡預警平台。執行：streamlit run app/main.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / '.env')

import streamlit as st  # noqa: E402
from app.data import BACKTEST, SIMULATION, load_platform_run, page_data  # noqa: E402
from app.views import customer, fairness, risk_list  # noqa: E402
from app.style import apply_platform_style  # noqa: E402

st.set_page_config(page_title='信用卡違約預警平台', layout='wide')
apply_platform_style()
st.logo(str(ROOT / 'app' / 'assets' / 'logo.svg'), size='large')

try:
    bundle = load_platform_run()
except Exception as exc:
    st.error(f'平台資料驗證失敗：{exc}')
    st.stop()

with st.container(key='toolbar', horizontal=True,
                  horizontal_alignment='distribute', vertical_alignment='center'):
    simulation = st.toggle('新資料預警（模擬）', value=False, key='simulation_mode')
    mode = SIMULATION if simulation else BACKTEST
    st.session_state['mode'] = mode
    df, meta = page_data(bundle, mode)
    context = (meta['run_id'], meta['predictions_sha256'], mode)
    if st.session_state.get('platform_context') != context:
        for key in list(st.session_state):
            if (isinstance(key, str) and key.startswith('customer_')) or key in ('exp', 'msg'):
                st.session_state.pop(key, None)
        st.session_state['platform_context'] = context

    with st.popover('模型與資料資訊'):
        for label, value in [('model_id', meta['model_id']), ('run_id', meta['run_id']),
                             ('policy_id', meta['policy_id']), ('資料層級', meta['level']),
                             ('模式', mode), ('門檻', meta['threshold']), ('規則', meta['rule'])]:
            st.caption(f'{label}：{value}')
        cap = meta['max_list_rate']
        st.caption('名單上限：不限制' if cap is None else f'名單上限：{cap:.0%}')

if meta['level'] == 'L1-H':
    st.warning('開發資料，非正式結果')
if mode == SIMULATION:
    st.warning('模擬，未串接真實銀行系統')
elif meta['level'] == 'L2':
    st.info('正式歷史回測（L2 測試集），不是即時銀行資料。')
elif meta['level'] == 'L1-H':
    st.info('L1-H 歷史回測僅供功能確認，不是正式效能結果。')


def show_risk_list():
    risk_list.render(df, meta, customer_page=customer_page)


def show_customer():
    customer.render(df, meta)


def show_fairness():
    fairness.render(df, meta)


customer_page = st.Page(show_customer, title='單一客戶查詢', icon=':material/person_search:',
                        url_path='customer', help='查詢客戶風險因素與產生說明及關懷草稿。')
pg = st.navigation([
    st.Page(show_risk_list, title='每月風險名單', icon=':material/format_list_bulleted:',
            url_path='risk-list', default=True, help='瀏覽本期預警名單、風險排名與行員摘要。'),
    customer_page,
    st.Page(show_fairness, title='公平性監控', icon=':material/balance:',
            url_path='fairness', help='檢視歷史回測的族群指標與模型公平性比較。'),
], position='top')
# Returning to the customer page always requires fresh approval, while drafts persist.
if st.session_state.get('platform_page') != pg.title:
    if pg.title == '單一客戶查詢':
        customer._invalidate_confirmation()
    st.session_state['platform_page'] = pg.title
if mode == BACKTEST and pg.title in ('每月風險名單', '單一客戶查詢'):
    st.info('若要使用模擬資料，請開啟上方工具列的「新資料預警（模擬）」開關。')
pg.run()

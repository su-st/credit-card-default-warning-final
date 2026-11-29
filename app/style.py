"""Fixed presentation rules for the platform chrome, never data or user input."""
import streamlit as st


def apply_platform_style():
    # These selectors were inspected in Chromium and depend on streamlit==1.67.0.
    # Native Streamlit color-scheme selects matching default light/dark surfaces.
    st.html("""<style>
[data-testid="stHeader"] {
    position: fixed;
    top: 0;
    z-index: 100;
}
[data-testid="stTopNav"] {
    justify-content: flex-end;
}
[data-testid="stTopNavLink"],
[data-testid="stTopNavLink"] [data-testid="stMarkdownContainer"] p {
    font-size: 18px;
}
[data-testid="stTopNavLink"] [data-testid="stIconMaterial"] {
    font-size: 20px;
}
/* Reserve the 60px header plus the 12px inter-layer gap in normal flow. */
[data-testid="stMainBlockContainer"] {
    padding-top: 72px;
}
/* Streamlit wraps a horizontal container, so its wrapper must stick too. */
[data-testid="stLayoutWrapper"]:has(> .st-key-toolbar) {
    position: sticky;
    top: 72px;
    z-index: 90;
    background-color: light-dark(#ffffff, #171614);
}
[data-testid="stLayoutWrapper"]:has(> .st-key-toolbar)::before {
    content: "";
    position: absolute;
    top: -12px;
    height: 12px;
    width: 100%;
    background-color: inherit;
}
.st-key-toolbar {
    position: sticky;
    top: 0;
    padding: 8px 0;
    background-color: light-dark(#ffffff, #171614);
    border-bottom: 1px solid light-dark(#dededd, #3d3d3b);
}
.st-key-toolbar [data-testid="stWidgetLabel"] p,
.st-key-toolbar [data-testid="stPopoverButton"] p {
    font-size: 15px;
}
</style>""")

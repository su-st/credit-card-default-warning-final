"""Navigate the actual registered callable pages in Streamlit AppTest.

Streamlit 1.67 AppTest.switch_page accepts file pages only. Resolve the callable
page from the runtime's navigation registry instead of guessing a page hash.
"""


def navigate(ui, url_path):
    matches = [page_hash for page_hash, page in ui._registered_pages.items()
               if page.get('url_pathname') == url_path]
    assert len(matches) == 1, f'Expected one registered page for {url_path}'
    ui._page_hash = matches[0]
    return ui.run()

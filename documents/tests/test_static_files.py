"""The page depends on htmx and the stylesheet; they must load with DEBUG off.

Regression test: with DEBUG off and no `collectstatic`, WhiteNoise used to
return 404 for these files, so the HTMX upload form silently did nothing.
"""

import pytest


@pytest.mark.parametrize(
    ("path", "content_type"),
    [("/static/vendor/htmx.min.js", "javascript"), ("/static/css/app.css", "text/css")],
)
def test_static_assets_are_served_without_collectstatic(client, settings, path, content_type):
    assert settings.DEBUG is False

    response = client.get(path)

    assert response.status_code == 200
    assert content_type in response["Content-Type"]

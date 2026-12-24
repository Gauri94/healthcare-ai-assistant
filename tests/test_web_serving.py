"""M13 step 6: FastAPI serves the built web UI (web/dist) on the same origin as the API.

Each test builds its own small dist/ folder and points app.main.WEB_DIST at it, so the
result doesn't depend on whether `npm run build` was run on this machine.
"""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.main import app

PAGE = '<!doctype html><html><head><script type="module" src="/assets/index-Ab12.js"></script></head>' \
       '<body><div id="root"></div></body></html>'


@pytest.fixture
def dist(tmp_path, monkeypatch):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text(PAGE)
    (tmp_path / "assets" / "index-Ab12.js").write_text("console.log('app');")
    (tmp_path / "assets" / "index-Cd34.css").write_text("body{}")
    # A dotfile INSIDE assets/ (a stray .env copied by mistake): only the name rule in
    # app/main.py stops this one, since it IS in the folder.
    (tmp_path / "assets" / ".env").write_text("not for the web")
    # A file NEXT TO dist/, standing in for app code or .env: it must stay unreachable.
    (tmp_path.parent / "secret.txt").write_text("not for the web")
    monkeypatch.setattr(main, "WEB_DIST", tmp_path)
    return tmp_path


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_the_bare_url_is_the_page_with_its_security_headers(client, dist):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert '<div id="root">' in response.text
    policy = response.headers["content-security-policy"]
    # SECURITY: scripts only from this origin, never inline; no framing by other sites.
    assert "script-src 'self';" in policy and "'unsafe-inline'" not in policy
    assert "frame-ancestors 'none'" in policy
    assert response.headers["cache-control"] == "no-cache"  # a new deploy is seen at once
    assert response.headers["x-content-type-options"] == "nosniff"


def test_a_head_request_gets_the_headers_without_the_page(client, dist):
    # Uptime monitors send HEAD. It was a 405 before (measured on the image with curl -I).
    for path in ("/", "/assets/index-Ab12.js"):
        response = client.head(path)
        assert (response.status_code, response.content) == (200, b"")
    assert "content-security-policy" in client.head("/").headers


@pytest.mark.parametrize("name, content_type", [
    ("index-Ab12.js", "text/javascript"),
    ("index-Cd34.css", "text/css"),
])
def test_assets_are_served_with_their_type_and_kept_for_a_year(client, dist, name, content_type):
    response = client.get(f"/assets/{name}")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(content_type)
    assert response.headers["cache-control"] == "public, max-age=31536000, immutable"


@pytest.mark.parametrize("path", [
    "/assets/missing.js",
    "/assets/..%2Fsecret.txt",         # an encoded slash: decoded to "../secret.txt"
    "/assets/..%2F..%2Fsecret.txt",
    "/assets/%2E%2E%2Fsecret.txt",     # the dots encoded too
    "/assets/..%5Csecret.txt",         # a backslash
    "/assets/.env",                    # a dotfile that exists in assets/
    "/assets/../index.html",           # the client tidies this to /index.html: not a route
])
def test_nothing_outside_assets_can_be_fetched(client, dist, path):
    # SECURITY (PATH TRAVERSAL): every one of these is a 404, and none returns the file.
    response = client.get(path)
    assert response.status_code == 404
    assert "not for the web" not in response.text


def test_the_api_still_answers_on_its_own_paths(client, dist):
    # The page is served at "/" and "/assets/..." only, so no API path is shadowed, and an
    # unknown path is still FastAPI's JSON 404, not the page.
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/me/deductible").status_code == 401
    unknown = client.get("/no-such-page")
    assert (unknown.status_code, unknown.json()) == (404, {"detail": "Not Found"})


def test_the_api_docs_page_isnt_under_the_strict_policy(client, dist):
    # /docs loads Swagger UI from a CDN; the policy is set on the UI page only, on purpose.
    assert "content-security-policy" not in client.get("/docs").headers

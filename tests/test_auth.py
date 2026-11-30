"""Login for the web version: nothing personal is reachable without it."""

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import server.app as web
from server.auth import COOKIE, Auth, hash_password, verify_password

PW = "correct horse battery"


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def locked(monkeypatch):
    """Server with a password set. TestClient without `with` skips startup, so
    no models load; routes that need the pipeline answer 503."""
    a = Auth(password_hash=hash_password(PW, iterations=1000), secret="s" * 40)
    monkeypatch.setattr(web, "auth", a)
    return TestClient(web.app, base_url="https://riya.test")


def login(client, pw=PW):
    return client.post("/api/login", json={"password": pw})


# -- hashing and tokens ------------------------------------------------------
def test_password_hash_roundtrip():
    h = hash_password("hunter22hunter", iterations=1000)
    assert h.startswith("pbkdf2_sha256$") and "hunter22" not in h
    assert verify_password("hunter22hunter", h)
    assert not verify_password("hunter22hunteR", h)
    assert not verify_password("x", "garbage")
    assert hash_password("same", 1000) != hash_password("same", 1000)  # salted


def test_tokens_sign_and_expire():
    clock = Clock()
    a = Auth(password="pw-pw-pw-pw", secret="k" * 40, session_days=1, clock=clock)
    t = a.issue()
    assert a.valid(t)
    assert not a.valid(t[:-2] + "xx")
    assert not Auth(password="pw-pw-pw-pw", secret="other" * 10).valid(t)
    exp, nonce, sig = t.split(".")
    assert not a.valid(f"{int(exp) + 999}.{nonce}.{sig}")  # can't extend it
    clock.t += 2 * 86400
    assert not a.valid(t)


def test_lockout_after_five_misses():
    clock = Clock()
    a = Auth(password_hash=hash_password(PW, 1000), secret="k" * 40, clock=clock)
    for _ in range(5):
        assert not a.check_login("1.2.3.4", "nope")
    assert a.locked("1.2.3.4")
    assert not a.check_login("1.2.3.4", PW)  # even the right one, while locked
    assert a.check_login("5.6.7.8", PW)  # other people unaffected
    clock.t += 16 * 60
    assert a.check_login("1.2.3.4", PW)


def test_secret_persists(tmp_path):
    f = tmp_path / "session_key"
    a = Auth(password="pw-pw-pw-pw", secret_file=f)
    b = Auth(password="pw-pw-pw-pw", secret_file=f)
    assert b.valid(a.issue())  # survives a restart
    assert oct(f.stat().st_mode)[-3:] == "600"


def test_no_password_means_localhost_only():
    a = Auth(secret="k" * 40)
    assert not a.enabled
    assert a.allowed(None, "127.0.0.1")
    assert not a.allowed(None, "203.0.113.9")
    assert not a.allowed(None, "")


# -- the server ---------------------------------------------------------------
def test_everything_private_is_locked(locked):
    assert locked.get("/", follow_redirects=False).headers["location"] == "/login"
    assert locked.get("/api/me").status_code == 401
    assert locked.post("/api/reset").status_code == 401
    assert locked.post("/api/chat", json={"text": "how much did I spend"}).status_code == 401
    assert locked.get("/health").json().keys() == {"status"}  # no details for strangers
    assert locked.get("/login").status_code == 200


def test_login_then_access(locked):
    r = login(locked)
    assert r.status_code == 200
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "secure" in cookie
    assert locked.get("/api/me").json()["authenticated"] is True
    assert locked.get("/", follow_redirects=False).status_code == 200
    assert locked.get("/login", follow_redirects=False).status_code == 303
    assert locked.post("/api/logout").status_code == 200
    locked.cookies.clear()
    assert locked.get("/api/me").status_code == 401


def test_wrong_password_rejected_and_locked_out(locked, monkeypatch):
    async def no_sleep(_):
        return None
    monkeypatch.setattr(web.asyncio, "sleep", no_sleep)
    for _ in range(5):
        assert login(locked, "wrong").status_code == 401
    assert login(locked).status_code == 429
    assert COOKIE not in locked.cookies


def test_forged_cookie_rejected(locked):
    locked.cookies.set(COOKIE, "9999999999.abc.forged")
    assert locked.get("/api/me").status_code == 401


def test_cross_site_post_refused(locked):
    login(locked)
    r = locked.post("/api/reset", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert locked.post("/api/reset", headers={"Origin": "https://riya.test"}).status_code == 200


def test_websocket_needs_login(locked):
    with pytest.raises(WebSocketDisconnect):
        with locked.websocket_connect("/ws"):
            pass
    login(locked)
    # The test client won't replay a Secure cookie over its ws:// URL; a real
    # browser sends it over wss://. Pass it by hand. (Its ws host is 'testserver'.)
    cookie = {"Cookie": f"{COOKIE}={locked.cookies[COOKIE]}"}
    with pytest.raises(WebSocketDisconnect):  # logged in, but from another site
        with locked.websocket_connect("/ws", headers={**cookie,
                                                      "Origin": "https://evil.example"}):
            pass
    # Logged in, same site: let through to the handler, which closes only
    # because no pipeline is loaded in tests (code 1013, not 4401).
    with pytest.raises(WebSocketDisconnect) as exc:
        with locked.websocket_connect("/ws", headers={**cookie,
                                                      "Origin": "http://testserver"}) as ws:
            ws.receive_json()
    assert exc.value.code == 1013


def test_proxied_request_never_counts_as_localhost(monkeypatch):
    monkeypatch.setattr(web, "auth", Auth(secret="k" * 40))  # no password set
    client = TestClient(web.app, client=("127.0.0.1", 5000))
    assert client.get("/api/me").status_code == 200
    r = client.get("/api/me", headers={"X-Forwarded-For": "203.0.113.9"})
    assert r.status_code == 401
    assert TestClient(web.app, client=("203.0.113.9", 5000)).get("/api/me").status_code == 401

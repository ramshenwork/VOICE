"""
Login for the web version of Riya.

She holds your memories, moods, spending and (soon) your home, so the web
server is locked by default:

  * Set a password once:  python -m server.auth
    It prints a WEB_PASSWORD_HASH=... line for .env (or the host's settings).
    The password itself is never stored, only a salted PBKDF2-SHA256 hash.
  * Logging in gives a signed, HttpOnly, SameSite=Strict session cookie that
    expires after SESSION_DAYS. Nothing readable by page scripts, nothing in URLs.
  * Wrong passwords are slowed down and an IP is locked out for 15 minutes
    after 5 misses.
  * No password set? Then only requests from this machine itself (localhost)
    are allowed, so a forgotten setting fails closed instead of open.

Standard library only.
"""

from __future__ import annotations

import base64
import getpass
import hashlib
import hmac
import logging
import os
import secrets
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

COOKIE = "riya_session"
ITERATIONS = 310_000
MAX_FAILS = 5
LOCKOUT_S = 15 * 60
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return "pbkdf2_sha256${}${}${}".format(
        iterations, base64.b64encode(salt).decode(), base64.b64encode(dk).decode())


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt, want = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.b64decode(salt), int(iters))
        return hmac.compare_digest(dk, base64.b64decode(want))
    except Exception:
        return False


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


class Auth:
    def __init__(self, password_hash: str = "", password: str = "", secret: str = "",
                 secret_file: Path | None = None, session_days: int = 30,
                 clock=time.time):
        if not password_hash and password:
            password_hash = hash_password(password)
        self.password_hash = password_hash
        self.session_s = max(1, session_days) * 86400
        self.clock = clock
        self._secret = (secret.encode() if secret else self._load_secret(secret_file))
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.password_hash)

    @staticmethod
    def _load_secret(path: Path | None) -> bytes:
        """A random signing key, kept on disk so logins survive a restart."""
        if path is None:
            return secrets.token_bytes(32)
        try:
            if path.exists():
                data = path.read_bytes().strip()
                if len(data) >= 32:
                    return data
            path.parent.mkdir(parents=True, exist_ok=True)
            data = secrets.token_hex(32).encode()
            path.write_bytes(data)
            os.chmod(path, 0o600)
            return data
        except OSError as exc:
            logger.warning("could not persist session key (%s); logins reset on restart", exc)
            return secrets.token_bytes(32)

    # -- sessions ----------------------------------------------------------
    def issue(self) -> str:
        exp = int(self.clock() + self.session_s)
        body = f"{exp}.{_b64(secrets.token_bytes(12))}"
        return f"{body}.{self._sign(body)}"

    def _sign(self, body: str) -> str:
        return _b64(hmac.new(self._secret, body.encode(), hashlib.sha256).digest())

    def valid(self, token: str | None) -> bool:
        if not token or token.count(".") != 2:
            return False
        body, sig = token.rsplit(".", 1)
        if not hmac.compare_digest(sig, self._sign(body)):
            return False
        try:
            return int(body.split(".", 1)[0]) > self.clock()
        except ValueError:
            return False

    def allowed(self, token: str | None, client_host: str | None) -> bool:
        """The one gate every protected route and the websocket go through."""
        if not self.enabled:
            return (client_host or "") in LOOPBACK
        return self.valid(token)

    # -- login attempts ----------------------------------------------------
    def locked(self, ip: str) -> bool:
        now = self.clock()
        with self._lock:
            fails = [t for t in self._fails.get(ip, []) if now - t < LOCKOUT_S]
            self._fails[ip] = fails
            return len(fails) >= MAX_FAILS

    def check_login(self, ip: str, password: str) -> bool:
        if not self.enabled or self.locked(ip):
            return False
        ok = verify_password(password or "", self.password_hash)
        if not ok:
            with self._lock:
                self._fails.setdefault(ip, []).append(self.clock())
        else:
            with self._lock:
                self._fails.pop(ip, None)
        return ok


def main() -> int:
    print("Set a password for Riya's web version.")
    pw = getpass.getpass("Password (min 10 characters): ")
    if len(pw) < 10:
        print("Too short. Use at least 10 characters.")
        return 1
    if getpass.getpass("Again: ") != pw:
        print("Didn't match.")
        return 1
    print("\nAdd this line to .env (or your host's environment settings):\n")
    print(f"WEB_PASSWORD_HASH={hash_password(pw)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

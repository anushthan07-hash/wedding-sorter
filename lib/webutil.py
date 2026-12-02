"""Small helpers shared by the Vercel functions in api/."""
import hashlib
import hmac
import json
import os


def env(name, default=""):
    return os.environ.get(name, default).strip()


def pw_ok(given, real):
    return bool(real) and hmac.compare_digest(str(given or "").strip().encode(), real.encode())


def photo_token(file_id):
    """Signature so /api/photo only serves photos that a search returned."""
    key = ("photo:" + env("GUEST_PASSWORD") + env("HF_TOKEN")).encode()
    return hmac.new(key, file_id.encode(), hashlib.sha256).hexdigest()[:20]


def read_body(handler, limit=6_000_000):
    n = int(handler.headers.get("content-length") or 0)
    if n > limit:
        raise ValueError("Request too large")
    return json.loads(handler.rfile.read(n) or b"{}")


def send_json(handler, obj, code=200):
    data = json.dumps(obj).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)

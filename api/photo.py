"""GET /api/photo?id=...&t=...  -> 2048 px JPEG of a matched photo (for "Download all").

Drive doesn't let browsers fetch its images directly into a ZIP, so this
passes them through. It only serves photos a search returned (signed token).
"""
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))

import hmac  # noqa: E402

import drive  # noqa: E402
from webutil import photo_token  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        fid, tok = (q.get("id") or [""])[0], (q.get("t") or [""])[0]
        if not fid or not hmac.compare_digest(tok, photo_token(fid)):
            self.send_response(403)
            self.end_headers()
            return
        try:
            data = drive.fetch_bytes(fid, 2048, tries=2)
        except Exception:
            self.send_response(502)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, max-age=86400")
        self.end_headers()
        self.wfile.write(data)

"""POST /api/search  {password, images: [dataURL, ...], strictness: 1..9}
-> {count, photos: [{id, name, t}]}

Cold start downloads the face models + index from the private HF dataset into
/tmp (a few seconds); warm requests take well under a second.
"""
import base64
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))

import numpy as np  # noqa: E402

from faceengine import DET_FILE, REC_FILE, FaceEngine, load_image  # noqa: E402
from faceindex import INDEX_FILE, FaceIndex, hf_download, hf_etag  # noqa: E402
from webutil import env, photo_token, pw_ok, read_body, send_json  # noqa: E402

REPO = env("INDEX_REPO", "Anushthan31/wedding-face-index")
TMP = "/tmp/wedding-sorter"
DEFAULT_THRESHOLD = 0.45      # tested on the sample folder (lots of sunglasses)
RECHECK_INDEX_S = 300

_lock = threading.Lock()
_state = {"engine": None, "index": None, "etag": None, "checked": 0}


def _engine():
    if _state["engine"] is None:
        mdir = os.path.join(TMP, "models")
        os.makedirs(mdir, exist_ok=True)
        for name in (DET_FILE, REC_FILE):
            dest = os.path.join(mdir, name)
            if not os.path.exists(dest):
                if not hf_download(REPO, "models/" + name, env("HF_TOKEN"), dest + ".part"):
                    raise RuntimeError(
                        f"Could not get face model {name} from {REPO}. Either HF_TOKEN in Vercel "
                        "can't see this private dataset (wrong token, or a fine-grained token "
                        "without read access to it) or INDEX_REPO is wrong.")
                os.replace(dest + ".part", dest)
        _state["engine"] = FaceEngine(mdir)
    return _state["engine"]


def _index():
    now = time.time()
    if _state["index"] is None or now - _state["checked"] > RECHECK_INDEX_S:
        _state["checked"] = now
        tag = hf_etag(REPO, INDEX_FILE, env("HF_TOKEN"))
        if _state["index"] is None or (tag and tag != _state["etag"]):
            raw = hf_download(REPO, INDEX_FILE, env("HF_TOKEN"))
            _state["index"] = FaceIndex.from_bytes(raw) if raw else FaceIndex()
            _state["etag"] = tag
    return _state["index"]


def _decode(data_url):
    b64 = data_url.split(",", 1)[-1]
    return load_image(base64.b64decode(b64), max_side=1280)


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body = read_body(self)
            if not pw_ok(body.get("password"), env("GUEST_PASSWORD")):
                return send_json(self, {"error": "Wrong guest password."}, 401)
            images = [x for x in (body.get("images") or [])[:3] if x]
            if not images:
                return send_json(self, {"error": "Please add a selfie first."}, 400)
            with _lock:
                engine, index = _engine(), _index()
                if index.n_faces == 0:
                    return send_json(self, {"error": "Photos are still being prepared. Please try again later."}, 503)
                embs = [e for e in (engine.selfie_embedding(_decode(x)) for x in images) if e is not None]
                if not embs:
                    return send_json(self, {"error": "No face found in that photo. Try a clear, front-facing selfie in good light."}, 422)
                strict = min(9, max(1, int(body.get("strictness", 5))))
                matches = index.search(np.stack(embs), DEFAULT_THRESHOLD + (strict - 5) * 0.025)
            photos = [{"id": fid, "name": os.path.basename(name), "t": photo_token(fid)}
                      for fid, name, _ in matches]
            send_json(self, {"count": len(photos), "photos": photos})
        except Exception as e:
            traceback.print_exc()
            send_json(self, {"error": f"Something went wrong: {e}"}, 500)

"""POST /api/admin  {password, action: status|scan|full|stop, folder}

Starts / stops the GitHub Actions scanner and reports its progress.
"""
import json
import os
import sys
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))

import drive  # noqa: E402
from faceindex import STATUS_FILE, read_json  # noqa: E402
from webutil import env, pw_ok, read_body, send_json  # noqa: E402

REPO = env("INDEX_REPO", "Anushthan31/wedding-face-index")
GH_REPO = env("GH_REPO", "anushthan07-hash/wedding-sorter")
WORKFLOW = "scan.yml"


def gh(path, method="GET", body=None):
    req = urllib.request.Request(
        f"https://api.github.com/repos/{GH_REPO}{path}", method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {env('GH_TOKEN')}",
                 "Accept": "application/vnd.github+json",
                 "User-Agent": "wedding-sorter"})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
        return json.loads(raw) if raw else {}


def runs():
    data = gh(f"/actions/workflows/{WORKFLOW}/runs?per_page=5")
    return [{"id": r["id"], "status": r["status"], "conclusion": r["conclusion"],
             "url": r["html_url"], "created": r["created_at"]}
            for r in data.get("workflow_runs", [])]


def status():
    st = read_json(REPO, STATUS_FILE, env("HF_TOKEN"))
    try:
        rs = runs()
        gh_error = None
    except Exception as e:
        rs, gh_error = [], str(e)
    return {"status": st, "runs": rs, "gh_error": gh_error,
            "running": any(r["status"] in ("queued", "in_progress", "waiting", "pending") for r in rs),
            "folder": st.get("folder") or env("DEFAULT_FOLDER")}


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body = read_body(self, 100_000)
            if not pw_ok(body.get("password"), env("ADMIN_PASSWORD")):
                return send_json(self, {"error": "Wrong admin password."}, 401)
            action = body.get("action", "status")
            if action in ("scan", "full"):
                folder = (body.get("folder") or "").strip()
                drive.folder_id_from_link(folder)  # validates the link
                if status()["running"]:
                    return send_json(self, {"error": "A scan is already running."}, 409)
                gh(f"/actions/workflows/{WORKFLOW}/dispatches", "POST",
                   {"ref": "main", "inputs": {"folder": folder, "mode": "full" if action == "full" else "new"}})
            elif action == "stop":
                for r in runs():
                    if r["status"] in ("queued", "in_progress", "waiting", "pending"):
                        gh(f"/actions/runs/{r['id']}/cancel", "POST")
            send_json(self, status())
        except ValueError as e:
            send_json(self, {"error": str(e)}, 400)
        except urllib.error.HTTPError as e:
            send_json(self, {"error": f"GitHub said {e.code}: {e.read().decode()[:200]}"}, 502)
        except Exception as e:
            traceback.print_exc()
            send_json(self, {"error": f"Something went wrong: {e}"}, 500)

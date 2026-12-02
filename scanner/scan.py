"""GitHub Actions scanner: fingerprint every new photo in the Drive folder.

Env: HF_TOKEN, INDEX_REPO, FOLDER, MODE (new|full), MODEL_DIR,
     GOOGLE_API_KEY (optional), GH_TOKEN + REPO + RUN_ID (to continue itself),
     TIME_BUDGET_MIN (default 320; a GitHub job may run at most 6 h).
"""
import json
import os
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))

from huggingface_hub import HfApi  # noqa: E402

import drive  # noqa: E402
from faceengine import FaceEngine, load_image  # noqa: E402
from faceindex import INDEX_FILE, STATUS_FILE, FaceIndex, hf_download  # noqa: E402

HF_TOKEN = os.environ["HF_TOKEN"]
REPO = os.environ.get("INDEX_REPO", "Anushthan31/wedding-face-index")
FOLDER = os.environ["FOLDER"]
MODE = os.environ.get("MODE", "new")
BUDGET = float(os.environ.get("TIME_BUDGET_MIN", "320")) * 60
DET_SIZE = int(os.environ.get("DET_SIZE", "960"))
WORKERS = 8
STATUS_EVERY = 180       # seconds
CHECKPOINT_EVERY = 1200  # seconds

api = HfApi(token=HF_TOKEN)
t0 = time.time()
status = {"state": "running", "folder": FOLDER, "mode": MODE,
          "run_id": os.environ.get("RUN_ID"), "started": t0, "log": []}


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    status["log"] = (status["log"] + [line])[-15:]


def put(name, data, msg):
    api.upload_file(path_or_fileobj=data, path_in_repo=name, repo_id=REPO,
                    repo_type="dataset", commit_message=msg)


def push_status(**kw):
    status.update(kw, updated=time.time())
    put(STATUS_FILE, json.dumps(status, indent=1).encode(), "status")


def save(index):
    put(INDEX_FILE, index.to_bytes(), f"index: {index.n_photos} photos, {index.n_faces} faces")
    log(f"Saved index: {index.n_photos} photos, {index.n_faces} faces")


def continue_in_new_job():
    """GitHub stops a job after 6 h, so start a fresh run to finish the rest."""
    repo, token = os.environ.get("REPO"), os.environ.get("GH_TOKEN")
    if not (repo and token):
        return False
    body = json.dumps({"ref": os.environ.get("GITHUB_REF_NAME", "main"),
                       "inputs": {"folder": FOLDER, "mode": "new"}}).encode()
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/actions/workflows/scan.yml/dispatches",
        data=body, method="POST",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    urllib.request.urlopen(req, timeout=30)
    return True


def main():
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    engine = FaceEngine(os.environ.get("MODEL_DIR", "models"))

    index = FaceIndex()
    if MODE != "full":
        raw = hf_download(REPO, INDEX_FILE, HF_TOKEN)
        if raw:
            index = FaceIndex.from_bytes(raw)
    log(f"Index loaded: {index.n_photos} photos, {index.n_faces} faces"
        + (" (full rescan: starting from zero)" if MODE == "full" else ""))

    files, method = drive.list_images(drive.folder_id_from_link(FOLDER), os.environ.get("GOOGLE_API_KEY") or None)
    log(f"Found {len(files)} photos in Drive ({method})")
    removed = index.remove_missing([f["id"] for f in files])
    if removed:
        log(f"Removed {removed} photos that are no longer in Drive")
    done_ids = index.scanned_ids()
    todo = [f for f in files if f["id"] not in done_ids]
    log(f"{len(todo)} new photos to scan")
    push_status(in_drive=len(files), method=method, total=len(todo), done=0, failed=0,
                photos=index.n_photos, faces=index.n_faces, message=f"Scanning {len(todo)} new photos")

    def load(f):
        try:
            return f, load_image(drive.fetch_bytes(f["id"], 2048)), None
        except Exception as e:
            return f, None, str(e)

    done = failed = 0
    last_status = last_ckpt = time.time()
    out_of_time = False
    with ThreadPoolExecutor(WORKERS) as pool:
        window = WORKERS * 4
        pending = [pool.submit(load, f) for f in todo[:window]]
        nxt = window
        while pending:
            if time.time() - t0 > BUDGET:
                out_of_time = True
                break
            fut = pending.pop(0)
            if nxt < len(todo):
                pending.append(pool.submit(load, todo[nxt]))
                nxt += 1
            f, img, err = fut.result()
            if img is None:
                failed += 1
                log(f"Could not read {f['name']}: {err}")
            else:
                _, emb = engine.faces(img, DET_SIZE)
                index.add(f["id"], f["name"], emb)
            done += 1
            now = time.time()
            if now - last_ckpt > CHECKPOINT_EVERY:
                save(index)
                last_ckpt = now
            if now - last_status > STATUS_EVERY:
                push_status(done=done, failed=failed, photos=index.n_photos, faces=index.n_faces)
                last_status = now
        for p in pending:
            p.cancel()

    save(index)
    if out_of_time and done < len(todo):
        log(f"Time limit reached after {done} photos; starting a new run for the rest")
        cont = continue_in_new_job()
        push_status(state="continuing" if cont else "partial", done=done, failed=failed,
                    photos=index.n_photos, faces=index.n_faces,
                    message="Continuing in a new run" if cont else "Paused: press Scan to continue")
    else:
        push_status(state="done", done=done, failed=failed, photos=index.n_photos,
                    faces=index.n_faces, finished=time.time(), message="Scan complete")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        log(f"ERROR: {e}")
        try:
            push_status(state="error", message=f"Error: {e}")
        except Exception:
            pass
        sys.exit(1)

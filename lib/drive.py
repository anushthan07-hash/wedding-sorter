"""Read a public ("anyone with the link") Google Drive folder without signing in.

Listing: Drive API with an API key if GOOGLE_API_KEY is set (reliable for any
size), otherwise Drive's public embedded folder view.
Images: Drive's public thumbnail endpoint (2048 px is ~1 MB instead of the
20 MB original), plenty for face detection.
"""
import html
import re
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (wedding-sorter)"}
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".tif", ".tiff")


def folder_id_from_link(link):
    link = (link or "").strip()
    m = re.search(r"folders/([A-Za-z0-9_-]{10,})", link) or re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", link)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{10,}", link):
        return link
    raise ValueError("That doesn't look like a Google Drive folder link.")


def _get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.headers.get("content-type", "")


# ---------------- listing ----------------
def _list_api(folder_id, api_key, path=""):
    import json
    out, folders, token = [], [], None
    while True:
        params = {
            "q": f"'{folder_id}' in parents and trashed=false",
            "fields": "nextPageToken,files(id,name,mimeType)",
            "pageSize": 1000, "key": api_key,
            "supportsAllDrives": "true", "includeItemsFromAllDrives": "true",
        }
        if token:
            params["pageToken"] = token
        data = json.loads(_get("https://www.googleapis.com/drive/v3/files?" + urllib.parse.urlencode(params))[0])
        for f in data.get("files", []):
            if f["mimeType"] == "application/vnd.google-apps.folder":
                folders.append((f["id"], path + f["name"] + "/"))
            elif f["mimeType"].startswith("image/"):
                out.append({"id": f["id"], "name": path + f["name"]})
        token = data.get("nextPageToken")
        if not token:
            break
    for fid, sub in folders:
        out += _list_api(fid, api_key, sub)
    return out


_ENTRY = re.compile(
    r'<div class="flip-entry" id="entry-([A-Za-z0-9_-]+)".*?<a href="([^"]+)".*?'
    r'<div class="flip-entry-title">([^<]*)</div>', re.S)


def _list_embedded(folder_id, path="", seen=None):
    seen = seen if seen is not None else set()
    if folder_id in seen:
        return []
    seen.add(folder_id)
    page = _get("https://drive.google.com/embeddedfolderview?id=" + folder_id)[0].decode("utf-8", "replace")
    out = []
    for fid, href, title in _ENTRY.findall(page):
        title = html.unescape(title)
        if "/folders/" in href:
            out += _list_embedded(fid, path + title + "/", seen)
        elif title.lower().endswith(IMAGE_EXT):
            out.append({"id": fid, "name": path + title})
    return out


def list_images(folder_id, api_key=None):
    """Returns (list of {id, name}, method used)."""
    if api_key:
        return _list_api(folder_id, api_key), "Drive API"
    return _list_embedded(folder_id), "public folder view"


# ---------------- images ----------------
def thumb_url(file_id, size=2048):
    return f"https://drive.google.com/thumbnail?id={file_id}&sz=w{size}"


def fetch_bytes(file_id, size=2048, tries=4):
    """Download a public Drive photo, resized by Drive, as JPEG bytes."""
    err = None
    for attempt in range(tries):
        try:
            data, ctype = _get(thumb_url(file_id, size))
            if ctype.startswith("image/"):
                return data
            err = f"not an image ({ctype})"
        except Exception as e:  # network hiccup / rate limit
            err = str(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(err)

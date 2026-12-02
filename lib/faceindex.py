"""The face index (one fingerprint per face) + helpers for the private HF dataset.

The index file holds no pictures, only 512-number fingerprints and Drive file ids.
It lives in a PRIVATE Hugging Face dataset so nobody can download it.
"""
import io
import json
import urllib.request

import numpy as np

INDEX_FILE = "faces_index.npz"
STATUS_FILE = "status.json"


class FaceIndex:
    def __init__(self):
        self.photo_ids, self.photo_names = [], []
        self.emb = np.zeros((0, 512), np.float16)
        self.face_photo = np.zeros((0,), np.int32)
        self.no_face = set()      # scanned photos with no usable face
        self._parts = []          # rows added since the last merge
        self._emb32 = None        # float32 copy used for searching

    # ----- persistence -----
    def to_bytes(self):
        self._merge()
        buf = io.BytesIO()
        np.savez(buf, photo_ids=np.array(self.photo_ids, dtype=str),
                 photo_names=np.array(self.photo_names, dtype=str),
                 emb=self.emb, face_photo=self.face_photo,
                 no_face=np.array(sorted(self.no_face), dtype=str))
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data):
        z = np.load(io.BytesIO(data), allow_pickle=False)
        ix = cls()
        ix.photo_ids = [str(x) for x in z["photo_ids"]]
        ix.photo_names = [str(x) for x in z["photo_names"]]
        ix.emb = z["emb"].astype(np.float16)
        ix.face_photo = z["face_photo"].astype(np.int32)
        ix.no_face = set(str(x) for x in z["no_face"])
        return ix

    # ----- edits -----
    @property
    def n_photos(self):
        return len(self.photo_ids) + len(self.no_face)

    @property
    def n_faces(self):
        return len(self.face_photo) + sum(len(p[1]) for p in self._parts)

    def scanned_ids(self):
        return set(self.photo_ids) | self.no_face

    def add(self, file_id, name, emb):
        if len(emb) == 0:
            self.no_face.add(file_id)
            return
        idx = len(self.photo_ids)
        self.photo_ids.append(file_id)
        self.photo_names.append(name)
        self._parts.append((emb.astype(np.float16), np.full(len(emb), idx, np.int32)))

    def _merge(self):
        if self._parts:
            self.emb = np.concatenate([self.emb] + [p[0] for p in self._parts])
            self.face_photo = np.concatenate([self.face_photo] + [p[1] for p in self._parts])
            self._parts = []
            self._emb32 = None

    def remove_missing(self, keep_ids):
        """Drop photos that are no longer in the Drive folder. Returns how many."""
        self._merge()
        keep_ids = set(keep_ids)
        self.no_face &= keep_ids
        keep = [i for i, pid in enumerate(self.photo_ids) if pid in keep_ids]
        removed = len(self.photo_ids) - len(keep)
        if removed:
            remap = -np.ones(len(self.photo_ids), np.int32)
            remap[keep] = np.arange(len(keep), dtype=np.int32)
            mask = remap[self.face_photo] >= 0
            self.emb = self.emb[mask]
            self.face_photo = remap[self.face_photo[mask]]
            self.photo_ids = [self.photo_ids[i] for i in keep]
            self.photo_names = [self.photo_names[i] for i in keep]
            self._emb32 = None
        return removed

    # ----- search -----
    def search(self, selfie_embs, threshold):
        """selfie_embs: kx512. Returns [(file_id, name, score)] best first."""
        self._merge()
        if len(self.face_photo) == 0:
            return []
        if self._emb32 is None:
            self._emb32 = self.emb.astype(np.float32)
        E = self._emb32
        q = np.asarray(selfie_embs, np.float32)
        sims = (E @ q.T).max(1)
        # Second pass: the guest's own wedding-day faces (same makeup, glasses,
        # lighting) are better "selfies" than the selfie itself. Average the
        # very confident matches with the selfie and search again.
        sure = np.where(sims >= threshold + 0.12)[0]
        if len(sure) >= 2:
            sure = sure[np.argsort(-sims[sure])][:30]
            centroid = np.vstack([q, E[sure]]).mean(0)
            centroid /= np.linalg.norm(centroid)
            sims = np.maximum(sims, E @ centroid)
        best = np.full(len(self.photo_ids), -1.0, np.float32)
        np.maximum.at(best, self.face_photo, sims)
        hits = np.where(best >= threshold)[0]
        hits = hits[np.argsort(-best[hits])]
        return [(self.photo_ids[i], self.photo_names[i], float(best[i])) for i in hits]


# ---------------- private HF dataset (plain HTTP, no extra packages) ----------------
def hf_url(repo, name):
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{name}"


def hf_download(repo, name, token, dest=None, timeout=300):
    """Returns bytes (or writes to dest and returns dest). None if the file doesn't exist."""
    req = urllib.request.Request(hf_url(repo, name), headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if dest is None:
                return r.read()
            with open(dest, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            return dest
    except urllib.error.HTTPError as e:
        if e.code in (401, 403) and not token:
            raise RuntimeError("HF_TOKEN is not set") from e
        if e.code in (401, 403):
            raise RuntimeError(
                f"Hugging Face refused HF_TOKEN (HTTP {e.code}) for {repo}. "
                "Check the token is valid and can read this private dataset.") from e
        if e.code == 404:
            return None
        raise


def hf_etag(repo, name, token):
    """Version tag of a file, to know when the index changed."""
    req = urllib.request.Request(hf_url(repo, name), method="HEAD",
                                 headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.headers.get("x-linked-etag") or r.headers.get("etag")
    except urllib.error.HTTPError as e:
        # HF answers HEAD of LFS files with a redirect that urllib follows; the
        # etag is on the first response, so fall back to the error's headers.
        return e.headers.get("x-linked-etag") or e.headers.get("etag")


def read_json(repo, name, token):
    raw = hf_download(repo, name, token)
    return json.loads(raw) if raw else {}

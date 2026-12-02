"""Face detection (SCRFD det_10g) + face fingerprint (ArcFace w600k_r50).

Only numpy + Pillow + onnxruntime, so the exact same code runs in the GitHub
scanner and in the Vercel search function (no OpenCV needed).
Models: InsightFace buffalo_l (free for non-commercial use).
"""
import io
import os

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

DET_FILE = "det_10g.onnx"
REC_FILE = "w600k_r50.onnx"

# Where the 5 face landmarks sit in a 112x112 aligned face (ArcFace standard)
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)


def load_image(data, max_side=None):
    """bytes -> RGB uint8 array (EXIF rotation applied, optionally downsized)."""
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.BILINEAR)
    return np.asarray(im)


def _umeyama(src, dst):
    """Similarity transform (rotation + uniform scale + shift) mapping src -> dst."""
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    cov = d.T @ s / n
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / ((s ** 2).sum() / n)
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = mu_d - scale * R @ mu_s
    return M


def _warp(img, M, size=112):
    """Affine-warp an RGB array into a size x size crop (bilinear, black border)."""
    A = np.vstack([M, [0, 0, 1]])
    inv = np.linalg.inv(A)  # PIL wants output->input mapping
    im = Image.fromarray(img).transform(
        (size, size), Image.AFFINE, data=tuple(inv[:2].reshape(-1)),
        resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    return np.asarray(im)


def _nms(dets, thresh=0.4):
    x1, y1, x2, y2, sc = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = sc.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        ovr = w * h / (areas[i] + areas[order[1:]] - w * h)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class FaceEngine:
    def __init__(self, model_dir, threads=None):
        so = ort.SessionOptions()
        so.log_severity_level = 3  # hide harmless "expected shape" warnings
        if threads:
            so.intra_op_num_threads = threads
        providers = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(os.path.join(model_dir, DET_FILE), so, providers=providers)
        self.rec = ort.InferenceSession(os.path.join(model_dir, REC_FILE), so, providers=providers)
        self.det_in = self.det.get_inputs()[0].name
        self.det_out = [o.name for o in self.det.get_outputs()]
        self.rec_in = self.rec.get_inputs()[0].name
        self.strides = [8, 16, 32]
        self._anchors = {}

    # ---------- detection ----------
    def detect(self, img, det_size=640, thresh=0.5):
        """img: RGB uint8. Returns (boxes Nx5 [x1,y1,x2,y2,score], kps Nx5x2)."""
        h, w = img.shape[:2]
        scale = min(det_size / w, det_size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        canvas = np.zeros((det_size, det_size, 3), dtype=np.float32)
        canvas[:nh, :nw] = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
        blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outs = self.det.run(self.det_out, {self.det_in: blob})
        outs = [o[0] if o.ndim == 3 else o for o in outs]  # drop batch dim if present

        scores_l, boxes_l, kps_l = [], [], []
        for i, stride in enumerate(self.strides):
            sc = outs[i].reshape(-1)
            bb = outs[i + 3] * stride
            kp = outs[i + 6] * stride
            fh = fw = det_size // stride
            key = (fh, stride)
            if key not in self._anchors:
                c = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32)
                c = (c * stride).reshape(-1, 2)
                self._anchors[key] = np.stack([c] * 2, axis=1).reshape(-1, 2)
            c = self._anchors[key]
            pos = np.where(sc >= thresh)[0]
            if pos.size == 0:
                continue
            b = np.stack([c[:, 0] - bb[:, 0], c[:, 1] - bb[:, 1],
                          c[:, 0] + bb[:, 2], c[:, 1] + bb[:, 3]], axis=-1)
            k = np.stack([np.stack([c[:, 0] + kp[:, j], c[:, 1] + kp[:, j + 1]], -1)
                          for j in range(0, 10, 2)], axis=1)
            scores_l.append(sc[pos]); boxes_l.append(b[pos]); kps_l.append(k[pos])
        if not scores_l:
            return np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)
        scores = np.concatenate(scores_l)
        boxes = np.concatenate(boxes_l) / scale
        kps = np.concatenate(kps_l) / scale
        dets = np.hstack([boxes, scores[:, None]]).astype(np.float32)
        keep = _nms(dets)
        return dets[keep], kps[keep].astype(np.float32)

    # ---------- fingerprint ----------
    def embed(self, img, kps_list):
        """Aligned 112x112 crops -> L2-normalised 512-d fingerprints (Nx512 float32)."""
        if len(kps_list) == 0:
            return np.zeros((0, 512), np.float32)
        crops = np.stack([_warp(img, _umeyama(k.astype(np.float64), ARCFACE_DST))
                          for k in kps_list]).astype(np.float32)
        blob = ((crops - 127.5) / 127.5).transpose(0, 3, 1, 2)
        out = [self.rec.run(None, {self.rec_in: blob[i:i + 32]})[0]
               for i in range(0, len(blob), 32)]
        emb = np.concatenate(out).astype(np.float32)
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)

    def faces(self, img, det_size=960, thresh=0.5, min_size=28):
        """Detect + fingerprint every usable face. Returns (boxes Nx5, emb Nx512)."""
        boxes, kps = self.detect(img, det_size, thresh)
        if len(boxes):
            side = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
            ok = side >= min_size
            boxes, kps = boxes[ok], kps[ok]
        return boxes, self.embed(img, kps)

    def selfie_embedding(self, img):
        """Fingerprint of the biggest face in a selfie, or None."""
        boxes, kps = self.detect(img, 640, 0.5)
        if len(boxes) == 0:
            return None
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        i = int(area.argmax())
        return self.embed(img, kps[i:i + 1])[0]

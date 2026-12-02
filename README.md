# Wedding Sorter

Guests upload a selfie and get every wedding photo they appear in, straight from a shared Google Drive folder.

```
Drive folder → GitHub Actions scan (free) → face index in a private HF dataset → Vercel site: selfie → matching photos
```

- `public/index.html`: guest page, plus the admin page at `#admin`
- `api/search.py`: selfie → matching photos (face model + index loaded from the private dataset)
- `api/photo.py`: 2048 px copies for "Download all"
- `api/admin.py`: starts or stops the scanner and shows progress
- `scanner/scan.py` + `.github/workflows/scan.yml`: fingerprints new photos, resumes itself past GitHub's 6-hour job limit
- `lib/`: face engine (InsightFace buffalo_l via onnxruntime), Drive reader, index

No photos, faces or passwords are stored in this repo.

Face models: InsightFace buffalo_l, free for non-commercial use only.

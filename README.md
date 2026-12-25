# Photo Sort

Find every event photo a person appears in, by face. Photographer (admin) uploads photos; clients upload a selfie and get back the photos they're in.

## Architecture

- **Backend:** FastAPI (`src/app.py`)
- **Face engine:** `face_recognition` (dlib) — `src/face_service.py`
- **Storage:** SQLite for metadata + face encodings, filesystem for photos — `src/db.py`
- **UI:** Jinja2 templates in `src/templates/`
- **Photos saved to:** `data/uploads/`
- **DB file:** `data/photos.db`

## Setup

```powershell
# from project root
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> If `face-recognition` / `dlib` fails to build on Windows, install a prebuilt `dlib` wheel matching your Python version first.

## Run

```powershell
$env:ADMIN_USER  = "admin"
$env:ADMIN_PASSWORD = "change-me"
python run.py
```

Then open:

- Client (face scan): http://127.0.0.1:8000/
- Admin (upload photos): http://127.0.0.1:8000/admin  (HTTP Basic auth)

## How it works

1. **Admin upload** (`POST /admin/upload`): each photo is saved to `data/uploads/`, all faces are detected, and each face's 128-d encoding is stored in SQLite linked to that photo.
2. **Client match** (`POST /match`): the user's selfie is encoded into one 128-d vector. We compute Euclidean distance against every stored encoding in one vectorized pass and return photos with any face within `threshold` (default `0.6`).
3. **Serving** (`GET /photo/{id}`): streams the original file.

## JSON API

`POST /api/match` (multipart) → `{ "matches": [{ "id": 1, "url": "/photo/1" }, ...] }`

## Environment variables

| Var | Default | Purpose |
|---|---|---|
| `ADMIN_USER` | `admin` | Admin Basic-auth user |
| `ADMIN_PASSWORD` | `admin123` | **Change this.** |
| `MATCH_THRESHOLD` | `0.6` | Default face-match distance |
| `PHOTO_SORT_DB` | `data/photos.db` | SQLite path |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server bind |

## Notes / next steps

- For large libraries, replace the linear scan with FAISS / pgvector.
- Add per-event isolation (event_id column) so multiple photographers can share one server.
- Add rate limiting on `/match` if exposed publicly.
- Consider storing only encodings (not selfies) for client privacy — current code already discards the selfie after matching.

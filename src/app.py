"""FastAPI application: photographer (admin) creates events and uploads photos
into them; clients pick an event and upload a face scan to retrieve their photos.
"""
import asyncio
import logging
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import (
    FastAPI, UploadFile, File, Form, HTTPException, Request, Depends, status
)
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from starlette.middleware.base import BaseHTTPMiddleware

from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from slowapi.middleware import SlowAPIMiddleware

import db
import face_service
from face_service import ImageDecodeError

# ---- Logging ---------------------------------------------------------------
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("photo_sort")

# ---- Paths -----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
UPLOAD_DIR = (PROJECT_DIR / "data" / "uploads").resolve()
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# ---- Config ----------------------------------------------------------------
ADMIN_USER = os.environ.get("ADMIN_USER", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")
MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", "0.6"))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))  # 25 MiB
MATCH_RATE_LIMIT = os.environ.get("MATCH_RATE_LIMIT", "10/minute")
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}

# Trust X-Forwarded-For when behind a reverse proxy (set TRUST_PROXY=1).
_TRUST_PROXY = os.environ.get("TRUST_PROXY", "") in ("1", "true", "yes")


def _client_ip(request: Request) -> str:
    if _TRUST_PROXY:
        fwd = request.headers.get("x-forwarded-for", "")
        if fwd:
            return fwd.split(",")[0].strip()
    return get_remote_address(request)


limiter = Limiter(key_func=_client_ip, default_limits=[])


# ---- Lifespan --------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    if ADMIN_PASSWORD == "admin123":
        log.warning(
            "ADMIN_PASSWORD is the default 'admin123'. "
            "Set ADMIN_PASSWORD env var before exposing this server."
        )
    log.info("DB at %s, uploads at %s", db.DB_PATH, UPLOAD_DIR)
    yield


# ---- App -------------------------------------------------------------------
app = FastAPI(title="Photo Sort", lifespan=lifespan)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Rate limiting
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)


@app.exception_handler(RateLimitExceeded)
async def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return Response(
        content='{"error":"rate_limited"}',
        status_code=429,
        media_type="application/json",
    )


# Security headers middleware
class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault(
            "Permissions-Policy", "geolocation=(), microphone=(), camera=(self)"
        )
        # Allow self images + inline styles used by templates.
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self'; "
            "frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
        )
        return resp


app.add_middleware(SecurityHeadersMiddleware)

security = HTTPBasic()


# ---- Auth ------------------------------------------------------------------
def require_admin(creds: HTTPBasicCredentials = Depends(security)) -> str:
    user_ok = secrets.compare_digest(creds.username, ADMIN_USER)
    pw_ok = secrets.compare_digest(creds.password, ADMIN_PASSWORD)
    if not (user_ok and pw_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return creds.username


# ---- Helpers ---------------------------------------------------------------
def _safe_ext(filename: str) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported file type: {ext or '(none)'}")
    return ext


async def _read_capped(file: UploadFile) -> bytes:
    """Read upload into memory with an enforced size cap.

    Reading in chunks lets us reject oversize uploads early instead of
    buffering the whole stream first.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {MAX_UPLOAD_BYTES} bytes",
            )
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(400, "Empty file")
    return b"".join(chunks)


async def _save_upload(file: UploadFile) -> tuple[str, Path, bytes]:
    ext = _safe_ext(file.filename or "")
    data = await _read_capped(file)
    stored_name = f"{uuid.uuid4().hex}{ext}"
    stored_path = UPLOAD_DIR / stored_name
    # Disk write is small and infrequent; sync write inside async handler is OK.
    with open(stored_path, "wb") as f:
        f.write(data)
    return file.filename or stored_name, stored_path, data


def _require_event(event_id: int):
    ev = db.get_event(event_id)
    if not ev:
        raise HTTPException(404, "Event not found")
    return ev


def _require_event_by_slug(slug: str):
    ev = db.get_event_by_slug(slug)
    if not ev:
        raise HTTPException(404, "Event not found")
    return ev


def _resolve_under_uploads(stored_path: str) -> Optional[Path]:
    """Return resolved Path only if it sits inside UPLOAD_DIR; else None."""
    try:
        p = Path(stored_path).resolve()
    except (OSError, RuntimeError):
        return None
    try:
        p.relative_to(UPLOAD_DIR)
    except ValueError:
        return None
    return p


# ---- Public pages ----------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    events = db.list_events()
    return templates.TemplateResponse(
        "index.html", {"request": request, "events": events}
    )


@app.get("/event/{slug}", response_class=HTMLResponse)
def event_page(slug: str, request: Request):
    ev = _require_event_by_slug(slug)
    return templates.TemplateResponse(
        "event.html", {"request": request, "event": ev}
    )


# ---- Admin pages -----------------------------------------------------------
@app.get("/admin", response_class=HTMLResponse)
def admin_home(request: Request, _user: str = Depends(require_admin)):
    events = db.list_events()
    return templates.TemplateResponse(
        "admin_events.html", {"request": request, "events": events}
    )


@app.post("/admin/events")
def admin_create_event(
    name: str = Form(...),
    slug: str = Form(""),
    _user: str = Depends(require_admin),
):
    if not name.strip():
        raise HTTPException(400, "Event name required")
    event_id = db.create_event(name, slug or None)
    log.info("Created event id=%s name=%r", event_id, name)
    return RedirectResponse(url=f"/admin/events/{event_id}", status_code=303)


@app.get("/admin/events/{event_id}", response_class=HTMLResponse)
def admin_event_page(
    event_id: int, request: Request, _user: str = Depends(require_admin)
):
    ev = _require_event(event_id)
    photos = db.list_photos(event_id=event_id)
    return templates.TemplateResponse(
        "admin_event.html",
        {"request": request, "event": ev, "photos": photos},
    )


@app.post("/admin/events/{event_id}/delete")
def admin_delete_event(event_id: int, _user: str = Depends(require_admin)):
    if event_id == 1:
        raise HTTPException(400, "Cannot delete the default event")
    paths = db.delete_event(event_id)
    for p in paths:
        resolved = _resolve_under_uploads(p)
        if resolved:
            try:
                resolved.unlink(missing_ok=True)
            except OSError as e:
                log.warning("Failed to unlink %s: %s", resolved, e)
    log.info("Deleted event id=%s (%d files)", event_id, len(paths))
    return RedirectResponse(url="/admin", status_code=303)


# ---- Photo serving ---------------------------------------------------------
@app.get("/photo/{photo_id}")
def serve_photo(photo_id: int):
    row = db.get_photo(photo_id)
    if not row:
        raise HTTPException(404, "Photo not found")
    path = _resolve_under_uploads(row["stored_path"])
    if path is None or not path.exists():
        raise HTTPException(404, "File missing on disk")
    return FileResponse(path, filename=row["filename"])


# ---- Admin upload ----------------------------------------------------------
@app.post("/admin/events/{event_id}/upload")
async def admin_upload(
    event_id: int,
    files: List[UploadFile] = File(...),
    _user: str = Depends(require_admin),
):
    _require_event(event_id)

    saved, skipped = [], []
    for f in files:
        try:
            original_name, stored_path, data = await _save_upload(f)
        except HTTPException as e:
            skipped.append({"filename": f.filename, "reason": e.detail})
            continue

        # Run CPU-bound encode off the event loop.
        try:
            encodings = await asyncio.to_thread(
                face_service.encode_faces_from_bytes, data
            )
        except ImageDecodeError as e:
            stored_path.unlink(missing_ok=True)
            skipped.append({"filename": f.filename, "reason": str(e)})
            continue
        except Exception as e:  # pragma: no cover - defensive
            log.exception("Encoding failed for %s", f.filename)
            stored_path.unlink(missing_ok=True)
            skipped.append({"filename": f.filename, "reason": f"encode error: {e}"})
            continue

        if not encodings:
            stored_path.unlink(missing_ok=True)
            skipped.append({"filename": f.filename, "reason": "no face detected"})
            continue

        photo_id = db.add_photo(event_id, original_name, str(stored_path), encodings)
        saved.append({"id": photo_id, "filename": original_name, "faces": len(encodings)})

    log.info(
        "Upload event=%d saved=%d skipped=%d", event_id, len(saved), len(skipped)
    )
    return {"event_id": event_id, "saved": saved, "skipped": skipped}


@app.post("/admin/photos/{photo_id}/delete")
def admin_delete_photo(photo_id: int, _user: str = Depends(require_admin)):
    row = db.get_photo(photo_id)
    if not row:
        raise HTTPException(404, "Photo not found")
    event_id = row["event_id"]
    stored = db.delete_photo(photo_id)
    if stored:
        resolved = _resolve_under_uploads(stored)
        if resolved:
            try:
                resolved.unlink(missing_ok=True)
            except OSError as e:
                log.warning("Failed to unlink %s: %s", resolved, e)
    return RedirectResponse(url=f"/admin/events/{event_id}", status_code=303)


# ---- Client match ----------------------------------------------------------
async def _do_match(data: bytes, threshold: float, event_id: int):
    """Run encode + DB scan in a thread; returns (encoding_or_None, ids)."""
    def _work():
        encoding = face_service.encode_single_face(data)
        if encoding is None:
            return None, []
        ids = face_service.find_matching_photo_ids(
            encoding, threshold=threshold, event_id=event_id
        )
        return encoding, ids
    return await asyncio.to_thread(_work)


@app.post("/event/{slug}/match")
@limiter.limit(MATCH_RATE_LIMIT)
async def match(
    slug: str,
    request: Request,
    selfie: UploadFile = File(...),
    threshold: float = Form(MATCH_THRESHOLD),
):
    ev = _require_event_by_slug(slug)
    data = await _read_capped(selfie)

    try:
        encoding, photo_ids = await _do_match(data, threshold, ev["id"])
    except ImageDecodeError as e:
        raise HTTPException(400, f"Could not process image: {e}")

    if encoding is None:
        return templates.TemplateResponse(
            "results.html",
            {
                "request": request,
                "event": ev,
                "matches": [],
                "error": "No face detected. Try a clearer, front-facing image.",
            },
        )

    matches = [db.get_photo(pid) for pid in photo_ids]
    matches = [m for m in matches if m is not None]

    return templates.TemplateResponse(
        "results.html",
        {"request": request, "event": ev, "matches": matches, "error": None},
    )


# ---- JSON API --------------------------------------------------------------
@app.post("/api/events/{slug}/match")
@limiter.limit(MATCH_RATE_LIMIT)
async def api_match(
    slug: str,
    request: Request,
    selfie: UploadFile = File(...),
    threshold: float = Form(MATCH_THRESHOLD),
):
    ev = _require_event_by_slug(slug)
    data = await _read_capped(selfie)

    try:
        encoding, photo_ids = await _do_match(data, threshold, ev["id"])
    except ImageDecodeError:
        return {"event": ev["slug"], "matches": [], "error": "bad_image"}

    if encoding is None:
        return {"event": ev["slug"], "matches": [], "error": "no_face_detected"}

    return {
        "event": ev["slug"],
        "matches": [{"id": pid, "url": f"/photo/{pid}"} for pid in photo_ids],
        "error": None,
    }


@app.get("/api/events")
def api_list_events():
    return [
        {"id": e["id"], "name": e["name"], "slug": e["slug"], "photos": e["photo_count"]}
        for e in db.list_events()
    ]


@app.get("/healthz")
def healthz():
    return {"ok": True}

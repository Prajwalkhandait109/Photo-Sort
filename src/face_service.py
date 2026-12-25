"""Face encoding + matching using the face_recognition library.

All functions here are CPU-bound and synchronous. Callers in async contexts
must dispatch them to a worker thread (e.g. ``asyncio.to_thread``).
"""
from __future__ import annotations

import io
import os
from typing import List, Optional, Set

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from db import all_encodings


def _fr():
    """Lazy import of face_recognition (avoids dlib import cost on cold start
    and lets DB-only tests run without dlib installed)."""
    import face_recognition  # noqa: WPS433
    return face_recognition


# Defuse decompression-bomb DoS. PIL aborts when an image declares more pixels
# than this. Default ~178M; we cap at 40M (~7000x6000) which is generous for
# event photography but rejects malicious files.
Image.MAX_IMAGE_PIXELS = int(os.environ.get("MAX_IMAGE_PIXELS", 40_000_000))

# Optional HEIC/HEIF support. Only enabled if pillow-heif is installed.
try:  # pragma: no cover
    import pillow_heif  # type: ignore
    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pass


class ImageDecodeError(ValueError):
    """Raised when the uploaded bytes are not a usable image."""


def _decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode bytes -> orientation-corrected RGB numpy array."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        # Apply EXIF orientation so faces aren't sideways.
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ImageDecodeError(f"unreadable image: {e}") from e
    return np.array(img)


def encode_faces_from_bytes(image_bytes: bytes) -> List[np.ndarray]:
    """Return list of 128-d face encodings found in the image bytes.

    Synchronous and CPU-bound; run via ``asyncio.to_thread`` from async code.
    """
    arr = _decode_image(image_bytes)
    fr = _fr()
    locations = fr.face_locations(arr, model="hog")
    return fr.face_encodings(arr, locations)


def encode_single_face(image_bytes: bytes) -> Optional[np.ndarray]:
    """For a selfie/face-scan: return the largest face's encoding, or None.

    Synchronous and CPU-bound.
    """
    arr = _decode_image(image_bytes)
    fr = _fr()
    locations = fr.face_locations(arr, model="hog")
    if not locations:
        return None
    # Pick the largest bounding box (typically the subject in a selfie).
    def area(loc):  # (top, right, bottom, left)
        t, r, b, l = loc
        return max(0, b - t) * max(0, r - l)
    locations.sort(key=area, reverse=True)
    encs = fr.face_encodings(arr, [locations[0]])
    return encs[0] if encs else None


def find_matching_photo_ids(
    query_encoding: np.ndarray,
    threshold: float = 0.6,
    event_id: Optional[int] = None,
) -> List[int]:
    """Return distinct photo IDs whose any face encoding matches the query.

    If ``event_id`` is given, the search is restricted to that event.
    Synchronous; loads encodings from SQLite then does a vectorized scan.
    """
    pairs = all_encodings(event_id=event_id)
    if not pairs:
        return []

    photo_ids = np.array([pid for pid, _ in pairs])
    encs = np.stack([e for _, e in pairs])
    dists = np.linalg.norm(encs - query_encoding, axis=1)
    mask = dists <= threshold
    matched: Set[int] = {int(pid) for pid in photo_ids[mask]}
    return sorted(matched)

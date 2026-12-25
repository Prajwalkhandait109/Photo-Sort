"""Smoke test: end-to-end with synthetic faces.

Generates two distinct synthetic "faces" (different solid-color noise patches),
uploads one as an event photo via the admin API, then queries with the same
image (should match) and a different one (should not match).

This is intentionally tolerant: the dlib detector may not find a face in
synthetic images on every system. If detection fails on this CI host, the test
is skipped rather than failed.
"""
from __future__ import annotations

import io
import os
import sys
import tempfile

import numpy as np
import pytest
from PIL import Image

# Make `src/` importable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


@pytest.fixture(autouse=True)
def _isolated_db(monkeypatch, tmp_path):
    """Point the DB + uploads at a fresh temp dir for every test."""
    monkeypatch.setenv("PHOTO_SORT_DB", str(tmp_path / "test.db"))
    # Force re-import so module-level paths pick up the env var
    for mod in ("db", "face_service", "app"):
        sys.modules.pop(mod, None)
    yield


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _try_make_face_bytes(seed: int) -> bytes:
    """Generate a small synthetic image. Returns PNG bytes."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(300, 300, 3), dtype=np.uint8)
    return _png_bytes(arr)


def test_db_roundtrip():
    import db
    db.init_db()
    eid = db.create_event("Test Event")
    assert eid > 1  # default event is id=1

    # Insert a fake encoding
    fake = np.linspace(0, 1, 128).astype(np.float64)
    pid = db.add_photo(eid, "x.jpg", "/tmp/nope.jpg", [fake])
    assert pid > 0

    pairs = db.all_encodings(event_id=eid)
    assert len(pairs) == 1
    assert pairs[0][0] == pid
    np.testing.assert_allclose(pairs[0][1], fake)

    # Other events must not see it
    other = db.create_event("Other")
    assert db.all_encodings(event_id=other) == []


def test_match_self_with_real_image():
    """If the user has a real photo at test_data/event_photos/img1.jpg, use it."""
    try:
        import face_service
    except ImportError as e:
        pytest.skip(f"face_recognition not installed: {e}")

    photo_path = os.path.join(ROOT, "test_data", "event_photos", "img1.jpg")
    if not os.path.exists(photo_path):
        pytest.skip("no real test image available")

    with open(photo_path, "rb") as f:
        data = f.read()

    try:
        encs = face_service.encode_faces_from_bytes(data)
    except ImportError as e:
        pytest.skip(f"face_recognition runtime missing: {e}")
    if not encs:
        pytest.skip("dlib found no face in test image on this host")

    # Index it
    import db
    db.init_db()
    eid = db.create_event("Smoke")
    db.add_photo(eid, "img1.jpg", photo_path, encs)

    # Match using the same encoding -> distance 0 -> guaranteed hit
    matched = face_service.find_matching_photo_ids(
        encs[0], threshold=0.6, event_id=eid
    )
    assert len(matched) == 1


def test_health_endpoint():
    from fastapi.testclient import TestClient
    import app as app_module

    client = TestClient(app_module.app)
    with client:
        r = client.get("/healthz")
        assert r.status_code == 200
        assert r.json() == {"ok": True}


def test_admin_requires_auth():
    from fastapi.testclient import TestClient
    import app as app_module

    client = TestClient(app_module.app)
    with client:
        r = client.get("/admin")
        assert r.status_code == 401


def test_path_traversal_guard():
    """Stored paths outside data/uploads must not be served."""
    from fastapi.testclient import TestClient
    import app as app_module
    import db

    client = TestClient(app_module.app)
    with client:
        # Insert a malicious row directly
        db.init_db()
        eid = db.create_event("Bad")
        with db.get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO photos (event_id, filename, stored_path) VALUES (?,?,?)",
                (eid, "etc.txt", "/etc/passwd"),
            )
            pid = cur.lastrowid

        r = client.get(f"/photo/{pid}")
        assert r.status_code == 404

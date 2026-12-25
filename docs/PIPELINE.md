# Photo Sort — Working Pipeline

End-to-end flow of the Photo Sort app: how a photographer's uploads become an index, and how a client's selfie returns the photos they appear in.

## 1. Startup

`python run.py` boots `app:app` (FastAPI, [src/app.py](src/app.py)).

On startup:
- `db.init_db()` ([src/db.py](src/db.py)) creates `data/photos.db` with three tables:
  - `events(id, name, slug)` — one per shoot/photographer.
  - `photos(id, event_id, filename, stored_path)` — one row per uploaded photo.
  - `face_encodings(id, photo_id, encoding BLOB)` — one row **per face** found in a photo.
- A `Default` event (id=1) is ensured.

## 2. Photographer (admin) flow

```
Browser → /admin (Basic auth)
        → POST /admin/events                 → creates event row, returns slug
        → GET  /admin/events/{id}            → upload form + photo grid
        → POST /admin/events/{id}/upload     → multi-file upload
```

For each uploaded file in `admin_upload` ([src/app.py](src/app.py)):

1. Validate ext (`.jpg/.jpeg/.png`), save bytes to `data/uploads/<uuid>.<ext>`.
2. Call `face_service.encode_faces_from_bytes(data)` ([src/face_service.py](src/face_service.py)):
   - PIL decodes bytes → RGB numpy array.
   - `face_recognition.face_locations(arr, model="hog")` → bounding boxes (uses dlib HOG detector from your models).
   - `face_recognition.face_encodings(arr, locations)` → list of 128-d vectors (uses the `dlib_face_recognition_resnet_model_v1` weights).
3. If zero faces: discard file, mark skipped.
4. Otherwise `db.add_photo(event_id, filename, stored_path, encodings)` inserts one `photos` row plus N `face_encodings` rows (each numpy vector serialized via `np.save` → BLOB).

So the DB ends up looking like:

```
events:           [1: Default] [2: Smith Wedding]
photos:           p10 → event 2, "IMG_0421.jpg"
face_encodings:   (p10, vec₁) (p10, vec₂) (p10, vec₃)   ← 3 faces in that photo
```

## 3. Client flow

```
Browser → GET  /                         → list of events
        → GET  /event/{slug}             → selfie upload form
        → POST /event/{slug}/match       → results page
```

Inside `match` ([src/app.py](src/app.py)):

1. Resolve event by slug → `event_id`.
2. `face_service.encode_single_face(selfie_bytes)`:
   - Same encode pipeline, but returns just the first 128-d vector (`query_vec`).
   - If no face found → render results page with an error.
3. `face_service.find_matching_photo_ids(query_vec, threshold, event_id)`:
   - `db.all_encodings(event_id=...)` pulls **only this event's** stored vectors. SQL:
     ```sql
     SELECT fe.photo_id, fe.encoding
     FROM face_encodings fe JOIN photos p ON p.id = fe.photo_id
     WHERE p.event_id = ?
     ```
   - Stack all encodings into one matrix `E` (shape `[N, 128]`).
   - Compute Euclidean distances in one shot: `dists = np.linalg.norm(E - query_vec, axis=1)`.
   - Keep `photo_id` where `dist ≤ threshold` (default `0.6` — same convention dlib/face_recognition uses).
   - De-duplicate (a photo with multiple matching faces still appears once).
4. For each matching `photo_id`, fetch the row and render the gallery. Each thumbnail is `<img src="/photo/{id}">`.
5. `GET /photo/{id}` reads `stored_path` from DB and `FileResponse`s the original file.

## 4. The role of the model files

The `face_recognition` package imports `face_recognition_models` and looks up four files:

| Function | Model file used |
|---|---|
| `face_locations(model="hog")` | dlib's built-in HOG detector (no file needed) |
| `face_locations(model="cnn")` | `mmod_human_face_detector.dat` |
| Landmark alignment | `shape_predictor_68_face_landmarks.dat` (or 5-point) |
| `face_encodings()` | `dlib_face_recognition_resnet_model_v1.dat` |

The local `face_recognition_models-master/` folder is the same package that hosts these `.dat` files. As long as it's `pip install`-ed (it's a dependency of `face-recognition==1.3.0`, so `pip install -r requirements.txt` already pulls it from PyPI; the local folder is just a copy), `face_recognition` finds the weights automatically — nothing is loaded manually.

Sanity-check the model paths with [src/check_models.py](src/check_models.py).

## 5. Distance / threshold intuition

- Two encodings of the *same* person typically distance ≈ **0.3–0.5**.
- Different people: typically **>0.6**.
- `threshold=0.6` is the library's recommended cutoff. Lower it (e.g. 0.5) for stricter matches if you get false positives; raise it (e.g. 0.65) if a person is missed.

## 6. End-to-end example

1. Photographer creates event "Smith Wedding" → slug `smith-wedding`.
2. Uploads 200 photos. After indexing, `face_encodings` has, say, 850 rows for `event_id=2` (avg 4.25 faces/photo).
3. The bride visits `/event/smith-wedding`, uploads a selfie.
4. Server encodes her face once → 1 vector. Compares against 850 vectors → ~1 ms of NumPy. Returns 37 distinct `photo_id`s.
5. Page shows 37 thumbnails, each linking to the original file for download.

Meanwhile, an unrelated event "Concert Night" (`event_id=3`) is *never* searched — strict isolation per event.

## 7. Extension points

| Want to... | Edit |
|---|---|
| Use CNN detector (slower, more accurate) | `face_locations(arr, model="cnn")` in [src/face_service.py](src/face_service.py) |
| Change default threshold | `MATCH_THRESHOLD` env var, or the form field |
| Add per-event passwords | Add `password_hash` column to `events`, gate `/event/{slug}` |
| Scale to >50k faces | Replace the linear NumPy scan in `find_matching_photo_ids` with FAISS |
| Multiple selfies per client | Loop `encode_faces_from_bytes` and OR the matched id sets |

## Summary

**detect → 128-d encode → store per-event → vector-distance scan → return photos**

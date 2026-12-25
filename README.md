# Biometric Face Authentication (`face-detection-biometrics`)

A local 1-to-1 face verification web app built with **Flask**, **OpenCV YuNet** (face detection), **OpenCV SFace** (128-d face embeddings), and a **Haar eye cascade** (basic blink check). Built as the standalone companion prototype for my Odoo ERP attendance internship work.

---

## How It Works (5 Simple Steps)

```
Webcam Frame (base64 from browser)
        │
        ▼
1. Face Detection (`yunet.onnx`)
   Finds faces and 5 facial landmarks (eyes, nose, mouth corners).
        │
        ▼
2. Basic Quality & Texture Checks
   Checks face size, alignment, blur (Laplacian), brightness,
   and bilateral texture variance.
        │
        ▼
3. Eye Check (`haarcascade_eye.xml`)
   `/api/detect_blink` checks if eyes appear open/closed.
        │
        ▼
4. Face Embedding (`sface.onnx`)
   Converts the aligned face into a normalized 128-number vector.
        │
        ▼
5. 1-to-1 Cosine Match
   Compares the vector against the selected user's saved vectors
   in `embeddings_gallery.json` and logs pass/fail to `access_log.txt` & `attendance.csv`.
```

---

## Project Structure — What Every File Actually Does

```text
face-detection-biometrics/
├── README.md                          # This guide
├── SIMPLE_README.md                   # Short quick-start note
├── HANDOVER_GUIDE.md                  # Internship handover documentation
├── walkthrough.md                     # Step-by-step usage walkthrough
├── LICENSE                            # MIT License
├── app.py                             # Flask server & all API routes
├── biometrics_engine.py               # Model loading, face alignment, eye check, logging
├── embeddings_gallery.example.json    # Empty sample schema for saved face vectors
├── requirements.txt                   # Python dependencies (Flask, OpenCV, NumPy, Waitress)
├── run.bat / setup.bat                # Windows setup & launch helpers
├── yunet.onnx                         # OpenCV YuNet face detector (~232 KB)
├── sface.onnx                         # OpenCV SFace recognizer (~38.7 MB)
├── haarcascade_eye.xml                # OpenCV Haar eye detector (~341 KB)
├── static/avatars/                    # Saved face crop thumbnails (gitignored)
├── templates/
│   ├── index.html                     # Legacy single-page UI
│   ├── index_home.html                # Landing page linking to User & Admin portals
│   ├── index_user.html                # User verification portal (webcam + blink UI)
│   └── index_admin.html               # Admin portal (enroll, delete, threshold, logs, CSV)
├── real_world_test.py                 # Local test script checking stored vectors & filters
├── test_enroll_and_verify.py          # Script to test enrollment & verification endpoints
└── test_video_liveness.py             # Script to test blink/liveness checks on video
```

### Quick File Reference Table

| File | Plain-English Role |
|---|---|
| `app.py` | Serves `/`, `/user`, `/admin` and API routes: `/api/users`, `/api/enroll`, `/api/verify`, `/api/detect_blink`, `/api/config/threshold`, `/api/delete_user`, `/api/clear`, `/api/logs`, `/api/attendance/download`. |
| `biometrics_engine.py` | Loads `yunet.onnx`, `sface.onnx`, and `haarcascade_eye.xml`. Handles base64 decoding, CLAHE contrast enhancement, eye checks, head-pose estimation, avatar saving, and log/CSV writing. |
| `yunet.onnx` | Pretrained OpenCV model that detects bounding boxes and 5 landmarks on a face. |
| `sface.onnx` | Pretrained OpenCV model that turns an aligned face crop into a 128-d embedding vector. |
| `haarcascade_eye.xml` | Pretrained OpenCV classifier used for simple open/closed eye detection. |
| `embeddings_gallery.example.json` | Example format showing how enrolled `{user_id: {name, vectors}}` records look (real gallery is gitignored). |
| `templates/index_user.html` | Browser camera UI for selecting a user ID, blinking, and running `/api/verify`. |
| `templates/index_admin.html` | Browser UI for 5-pose enrollment, adjusting threshold, viewing logs, deleting users, and exporting CSV. |
| `real_world_test.py` | Runs local checks against saved gallery vectors, blur, brightness, texture variance, and stranger frames. |

---

## How to Run Locally

```bash
pip install -r requirements.txt
python app.py
```

Open:
- Home: `http://127.0.0.1:5000/`
- User Portal: `http://127.0.0.1:5000/user`
- Admin Portal: `http://127.0.0.1:5000/admin`

---

## Honest Scope & Known Limitations

- **Companion Odoo addon:** The Odoo ERP integration (`hr.attendance` + RBAC XML/CSV) was built during my internship and is **not** included in this standalone public repo.
- **Test baseline note:** The `"5/5 genuine match"` test in `real_world_test.py` compares **stored gallery embeddings with each other** rather than live webcam captures. It verifies template consistency, not real-world accuracy (FAR/FRR).
- **Local prototype defaults:** In the current code, admin routes do not require login, `/api/verify` does not enforce a server-side blink token, embeddings are stored unencrypted locally, and `app.py` starts with `debug=True` on `0.0.0.0`. **Run locally on a trusted network only — do not expose publicly as-is.**
- **Basic anti-spoofing:** Haar cascade eye checks and bilateral texture variance are simple heuristics, not a production-grade Presentation Attack Detection (PAD) model.

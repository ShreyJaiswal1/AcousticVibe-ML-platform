import os, uuid, shutil, tempfile
import numpy as np
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sklearn.decomposition import PCA

from src.core.db import VECTOR_DATABASE, METADATA_DATABASE, db_lock, save_databases
from src.services.downloader import fetch_youtube_metadata, extract_raw_audio, robust_cleanup, sanitize_track_id
from src.services.embedder import compute_embedding
from src.services.dsp import extract_audio_features
from src.services.recommender import recommend_similar_songs, recommend_playlist
from src.api.schemas import IngestRequest, RecommendRequest, PlaylistRequest

router = APIRouter()
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui", "templates"))

@router.get("/", response_class=HTMLResponse)
def serve_ui_dashboard(request: Request):
    return templates.TemplateResponse(request, "index.html", {"request": request})

@router.post("/ingest")
def ingest_song(payload: IngestRequest):
    youtube_url = payload.youtube_url
    if not payload.track_id or not payload.title:
        try:
            meta = fetch_youtube_metadata(youtube_url)
            track_id = payload.track_id or meta["track_id"]
            title = payload.title or meta["title"]
            if not track_id or not title: raise ValueError()
        except Exception:
            raise HTTPException(status_code=400, detail="Failed to resolve YouTube metadata")
    else:
        track_id, title = payload.track_id, payload.title
        
    with db_lock:
        if track_id in VECTOR_DATABASE:
            return {"status": "skipped", "message": f"Track {track_id} already exists"}
            
    audio_file = None
    try:
        audio_file = extract_raw_audio(youtube_url, track_id)
        embedding = compute_embedding(audio_file)
        features = extract_audio_features(audio_file)
        
        with db_lock:
            VECTOR_DATABASE[track_id] = embedding
            METADATA_DATABASE[track_id] = {"title": title, "youtube_url": youtube_url, "features": features}
            save_databases()
        return {"status": "success", "track_id": track_id, "title": title, "vector_dimensions": embedding.shape[0], "features": features}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if audio_file: robust_cleanup(audio_file)

@router.post("/recommend")
def recommend_similar_songs_endpoint(payload: RecommendRequest):
    res = recommend_similar_songs(payload.track_id, payload.limit)
    if res is None: raise HTTPException(status_code=404, detail="Track not found")
    return res

@router.post("/recommend/playlist")
def recommend_playlist_endpoint(payload: PlaylistRequest):
    try: return recommend_playlist(payload.seed_tracks, payload.limit)
    except KeyError as e: raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e: raise HTTPException(status_code=400, detail=str(e))

@router.get("/library")
def get_library():
    with db_lock:
        return {"tracks": [{"track_id": tid, "title": m["title"], "youtube_url": m["youtube_url"], "features": m.get("features", {})} for tid, m in METADATA_DATABASE.items()]}

@router.get("/projection")
def get_vector_projection():
    with db_lock:
        if not VECTOR_DATABASE: return {"points": []}
        track_ids = list(VECTOR_DATABASE.keys())
        embeddings = [VECTOR_DATABASE[tid] for tid in track_ids]
    
    if len(track_ids) == 1:
        points = [{"track_id": track_ids[0], "title": METADATA_DATABASE[track_ids[0]]["title"], "x": 0.5, "y": 0.5}]
    elif len(track_ids) == 2:
        points = [
            {"track_id": track_ids[0], "title": METADATA_DATABASE[track_ids[0]]["title"], "x": 0.25, "y": 0.25},
            {"track_id": track_ids[1], "title": METADATA_DATABASE[track_ids[1]]["title"], "x": 0.75, "y": 0.75}
        ]
    else:
        projected = PCA(n_components=2).fit_transform(np.vstack(embeddings))
        x_min, x_max = projected[:, 0].min(), projected[:, 0].max()
        y_min, y_max = projected[:, 1].min(), projected[:, 1].max()
        xr = (x_max - x_min) if (x_max - x_min) > 1e-5 else 1.0
        yr = (y_max - y_min) if (y_max - y_min) > 1e-5 else 1.0
        
        points = []
        for i, tid in enumerate(track_ids):
            m = METADATA_DATABASE[tid]
            points.append({
                "track_id": tid, "title": m["title"],
                "x": round(float((projected[i, 0] - x_min) / xr), 4),
                "y": round(float((projected[i, 1] - y_min) / yr), 4),
                "bpm": m.get("features", {}).get("bpm", 120),
                "estimated_key": m.get("features", {}).get("estimated_key", "Unknown")
            })
    return {"points": points}

@router.post("/ingest/file")
def ingest_local_file(track_id: str = Form(...), title: str = Form(...), file: UploadFile = File(...)):
    with db_lock:
        if track_id in VECTOR_DATABASE: return {"status": "skipped", "message": f"Track {track_id} already exists"}
    
    tmp = os.path.join(tempfile.gettempdir(), f"temp_upload_{sanitize_track_id(track_id)}_{uuid.uuid4().hex[:8]}.wav")
    try:
        with open(tmp, "wb") as buf: shutil.copyfileobj(file.file, buf)
        embedding = compute_embedding(tmp)
        features = extract_audio_features(tmp)
        
        with db_lock:
            VECTOR_DATABASE[track_id] = embedding
            METADATA_DATABASE[track_id] = {"title": title, "youtube_url": "Local File Upload", "features": features}
            save_databases()
        return {"status": "success", "track_id": track_id, "vector_dimensions": embedding.shape[0], "features": features}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        robust_cleanup(tmp)

@router.get("/health")
def health_check():
    with db_lock: return {"status": "online", "registered_vectors_count": len(VECTOR_DATABASE)}

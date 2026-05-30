import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.core.db import VECTOR_DATABASE, METADATA_DATABASE, db_lock

def recommend_similar_songs(target_id: str, limit: int) -> dict:
    with db_lock:
        if target_id not in VECTOR_DATABASE: return None
        target_vec = VECTOR_DATABASE[target_id].reshape(1, -1)
        candidates = [(cid, METADATA_DATABASE[cid]) for cid in VECTOR_DATABASE if cid != target_id]
        if not candidates: return {"query_track_id": target_id, "recommendations": []}
        candidate_vectors = np.vstack([VECTOR_DATABASE[cid] for cid, _ in candidates])
        target_meta = METADATA_DATABASE.get(target_id, {})
    
    scores = cosine_similarity(target_vec, candidate_vectors)[0]
    tf = target_meta.get("features", {})
    t_bpm, t_arousal, t_valence = tf.get("bpm", 120.0), tf.get("arousal", 0.5), tf.get("valence", 0.5)
    
    results = []
    for (cid, meta), score in zip(candidates, scores):
        cf = meta.get("features", {})
        c_bpm, c_arousal, c_valence = cf.get("bpm", 120.0), cf.get("arousal", 0.5), cf.get("valence", 0.5)
        
        a_sim = np.exp(-((abs(t_arousal - c_arousal)) / 0.15) ** 2)
        v_sim = np.exp(-((abs(t_valence - c_valence)) / 0.20) ** 2)
        t_sim = np.exp(-((abs(t_bpm - c_bpm)) / 20.0) ** 2)
        
        mult = 0.01 + 0.99 * (a_sim * v_sim * t_sim)
        results.append({
            "track_id": cid, "title": meta["title"], "youtube_url": meta["youtube_url"],
            "similarity_score": round(float(score) * mult, 4),
            "semantic_score": round(float(score), 4),
            "acoustic_score": round(float(a_sim * v_sim * t_sim), 4),
            "features": cf
        })
    results.sort(key=lambda x: x["similarity_score"], reverse=True)
    return {"query_track_id": target_id, "recommendations": results[:limit]}

def recommend_playlist(seed_tracks: list, limit: int) -> dict:
    if not seed_tracks: return None
    with db_lock:
        missing = [s for s in seed_tracks if s not in VECTOR_DATABASE]
        if missing: raise KeyError(f"Seed tracks not found: {missing}")
        mean_vec = np.mean([VECTOR_DATABASE[s] for s in seed_tracks], axis=0).reshape(1, -1)
        candidates = [(cid, METADATA_DATABASE[cid]) for cid in VECTOR_DATABASE if cid not in seed_tracks]
        if not candidates: return {"seeds": seed_tracks, "recommendations": []}
        candidate_vectors = np.vstack([VECTOR_DATABASE[cid] for cid, _ in candidates])
    
    scores = cosine_similarity(mean_vec, candidate_vectors)[0]
    results = [{"track_id": cid, "title": meta["title"], "youtube_url": meta["youtube_url"], "similarity_score": float(score), "features": meta.get("features", {})} for (cid, meta), score in zip(candidates, scores)]
    results.sort(key=lambda x: x["similarity_score"], reverse=True)
    return {"seeds": seed_tracks, "recommendations": results[:limit]}

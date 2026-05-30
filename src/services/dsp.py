import numpy as np
import librosa

def estimate_key_ks(chroma_means: list) -> str:
    major_profile = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    minor_profile = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
    pitch_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    
    chroma = np.array(chroma_means) - np.mean(chroma_means)
    std_c = np.std(chroma)
    if std_c < 1e-6: return "Unknown"
    
    best_corr, best_key = -2.0, "Unknown"
    for i in range(12):
        for profile, name_suffix in [(major_profile, "Major"), (minor_profile, "Minor")]:
            shifted = np.roll(profile, i) - np.mean(profile)
            corr = np.sum(chroma * shifted) / (12 * std_c * np.std(shifted))
            if corr > best_corr:
                best_corr, best_key = corr, f"{pitch_names[i]} {name_suffix}"
    return best_key

def extract_audio_features(audio_path: str) -> dict:
    fallback = {"bpm": 120.0, "energy": 0.1, "brightness": 2000.0, "noisiness": 0.05, "flatness": 0.01, "chroma": [0.083]*12, "estimated_key": "Unknown", "arousal": 0.3, "valence": 0.4, "mood_category": "Sad & Melancholy"}
    try:
        y, sr = librosa.load(audio_path, sr=22050, mono=True)
    except Exception:
        return fallback
    wl = int(30.0 * sr)
    if len(y) > wl:
        hl = int(5.0 * sr)
        best_start = max(range(0, len(y) - wl, hl), key=lambda s: np.sqrt(np.mean(y[s : s + wl]**2)))
        y = y[best_start : best_start + wl]
    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo[0]) if isinstance(tempo, (list, np.ndarray)) else float(tempo)
        bpm = bpm * 2 if bpm < 55 else bpm / 2 if bpm > 190 else bpm
        
        energy = float(np.mean(librosa.feature.rms(y=y)))
        brightness = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        noisiness = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
        chroma = np.mean(librosa.feature.chroma_cens(y=y, sr=sr), axis=1).tolist()
        estimated_key = estimate_key_ks(chroma)
        
        norm_bpm = np.clip((bpm - 60.0) / 120.0, 0.0, 1.0)
        norm_energy = np.clip(energy / 0.30, 0.0, 1.0)
        norm_brightness = np.clip((brightness - 500.0) / 3000.0, 0.0, 1.0)
        norm_flatness = np.clip(flatness / 0.08, 0.0, 1.0)
        
        arousal = float(np.clip(0.5 * norm_energy + 0.3 * norm_bpm + 0.2 * norm_brightness, 0.0, 1.0))
        valence = float(np.clip(0.4 * (1.0 if "Major" in estimated_key else 0.2) + 0.3 * (1.0 - norm_flatness) + 0.3 * norm_brightness, 0.0, 1.0))
        mood = ("Energetic & Happy" if valence > 0.5 else "Energetic & Dark/Aggressive") if arousal > 0.5 else ("Calm & Soothing" if valence > 0.5 else "Sad & Melancholy")
        
        return {
            "bpm": round(bpm, 1), "energy": round(energy, 4), "brightness": round(brightness, 2), "noisiness": round(noisiness, 4),
            "flatness": round(flatness, 4), "chroma": [round(x, 4) for x in chroma], "estimated_key": estimated_key,
            "arousal": round(arousal, 3), "valence": round(valence, 3), "mood_category": mood
        }
    except Exception:
        return fallback

import torch, librosa, numpy as np
from transformers import Wav2Vec2FeatureExtractor, AutoModel

MODEL_NAME = "m-a-p/MERT-v1-95M"
processor, model, device = None, None, None

def load_mert_lazy():
    global processor, model, device
    if model is None:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()

def compute_mert_embedding(audio_path: str) -> np.ndarray:
    load_mert_lazy()
    try:
        y, sr = librosa.load(audio_path, sr=24000, mono=True)
    except Exception:
        return np.zeros((768,))
    wl = int(30.0 * sr)
    if len(y) > wl:
        hl = int(5.0 * sr)
        best_start = max(range(0, len(y) - wl, hl), key=lambda s: np.sqrt(np.mean(y[s : s + wl]**2)))
        y = y[best_start : best_start + wl]
    inputs = {k: v.to(device) for k, v in processor(y, sampling_rate=sr, return_tensors="pt").items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    stacked = torch.stack([outputs.hidden_states[i] for i in range(9, 13)])
    return torch.mean(torch.mean(stacked, dim=0), dim=1).squeeze(0).cpu().numpy()

def compute_embedding(audio_path: str) -> np.ndarray:
    return compute_mert_embedding(audio_path)

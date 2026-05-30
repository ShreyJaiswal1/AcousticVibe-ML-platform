# AcousticVibe-ML Platform
### Local-First Semantic Audio Embedding & Russel Circumplex Mood Engine

AcousticVibe-ML is a professional, high-performance, and fully local music recommendation and timbral analysis platform. It combines raw timbral semantic embeddings generated via a local **MERT-v1-95M Transformer** model with a psychological **Russel Circumplex Mood Model** derived from acoustic Digital Signal Processing (DSP) features.

By pairing deep learning representation with strict, explainable acoustic penalty gates, the platform mathematically eliminates mood and tempo mismatches (e.g. preventing a slow melancholy song from recommending a fast energetic track), achieving near-perfect vibe consistency.

---

## 🏗️ System Architecture Design

```mermaid
graph TD
    subgraph Ingestion Pipeline [1. Ingestion Pipeline]
        A[YouTube URL / Local Audio File] --> B[FastAPI API: /ingest]
        B --> C[Downloader: yt-dlp & FFmpeg wav converter]
        C --> D[Audio WAV File]
        D --> E[Neural Embedder: local MERT Transformer]
        D --> F[DSP Analyzer: librosa pitch/tempo/flatness]
        E --> G[768-D Semantic Vector]
        F --> H[Arousal & Valence Synthesis]
        H --> I[Russel Mood Category]
        G --> J[(Thread-Safe DB: music_db.pkl)]
        I --> J
    end

    subgraph Recommendation Engine [2. Recommendation Engine]
        K[FastAPI API: /recommend] --> L[Load Query Track Target Vector]
        J --> L
        J --> M[Load Candidate Vectors & DSP Features]
        L & M --> N[Stacked Cosine Similarity Matrix]
        N --> O[Semantic score: 0.0 to 1.0]
        M --> P[Acoustic Penalty Gate: Gaussian Tempo/Arousal/Valence decays]
        O & P --> Q[Hybrid Similarity Score: semantic * acoustic_decay]
        Q --> R[Camelot Wheel Key Transition Sorting]
        R --> S[Ranked top-N Recommended JSON results]
    end

    subgraph Front-End Platform [3. UI Dashboard]
        S --> T[Zinc-themed HTML5 Dashboard]
        J --> U[PCA 2D Spatial Projection Engine]
        U --> V[Interactive 2D Coordinate Map Canvas]
    end
```

---

## 🛠️ Key Technical Components

### 1. Neural Semantic Embedder (`embedder.py`)
- Employs the **MERT-v1-95M** transformer model locally.
- **Dynamic RMS Windows**: Prior to model inference, a sliding 30-second window with the highest dynamic RMS energy is isolated to extract the most active audio segment.
- **Multi-Layer Pooling**: Extracts and averages the hidden states of layers 9 through 12 to resolve noisy frame-level MLM pre-training anomalies, outputting a high-fidelity **768-D** vector representation.
- **Lazy Loading**: The model is loaded into memory only upon the first ingestion request, reducing server startup latency to **0.0 seconds**.

### 2. Russel Circumplex Mood Engine (`dsp.py`)
Calculates a track's psychological mood coordinates from standard DSP descriptors:
- **Arousal (Energy/Intensity)**: Mapped from normalized beat-tracker tempo (BPM), RMS energy, and Spectral Centroid (brightness).
  $$\text{Arousal} = 0.5 \times \text{NormRMS} + 0.3 \times \text{NormBPM} + 0.2 \times \text{NormCentroid}$$
- **Valence (Positivity/Sadness)**: Mapped from Key Mode (Major vs. Minor), Spectral Flatness (timbres and noise levels), and Spectral Centroid.
  $$\text{Valence} = 0.4 \times \text{KeyMode} + 0.3 \times (1.0 - \text{NormFlatness}) + 0.3 \times \text{NormCentroid}$$
- **Russell Quadrant Categorization**:
  - *High Arousal, High Valence* $\rightarrow$ **Energetic & Happy**
  - *High Arousal, Low Valence* $\rightarrow$ **Energetic & Dark/Aggressive**
  - *Low Arousal, High Valence* $\rightarrow$ **Calm & Soothing**
  - *Low Arousal, Low Valence* $\rightarrow$ **Sad & Melancholy**

### 3. Strict Gaussian Similarity Penalty Gates (`recommender.py`)
Cosine similarities between the query MERT vector and candidate vectors are scaled by a strict three-dimensional acoustic penalty gate:
$$\text{Gate} = 0.01 + 0.99 \times \left( e^{-\frac{\Delta A^2}{0.15^2}} \times e^{-\frac{\Delta V^2}{0.20^2}} \times e^{-\frac{\Delta BPM^2}{20.0^2}} \right)$$
If a candidate song has contrasting tempo, intensity, or emotional positivity, this gate multiplier drops to **near-zero (0.01)**, suppressing the candidate completely from recommendations.

### 4. PCA Coordinate Projection (`routers.py`)
Real-time Principal Component Analysis (PCA) projections scale the 768-D semantic vectors down into normalized 2D coordinate spaces `[0,1]` dynamically for interactive canvas visualization.

---

## 📁 Layered Project Layout

```
mert/
├── server.py                        # Minimal entry runner (uvicorn server config)
├── requirements.txt                 # Complete project dependencies
├── .gitignore                       # Production python, environment, & db ignores
├── README.md                        # Documentation and architecture specification
├── music_db.pkl                     # Local thread-safe serialized vector database
│
└── src/
    ├── __init__.py                  # Package descriptor
    │
    ├── core/
    │   ├── config.py                # Centralized config, model name, and database versions
    │   └── db.py                    # Thread-safe read/write pickle operations under db_lock
    │
    ├── services/
    │   ├── downloader.py            # yt-dlp downloader & Windows robust_cleanup garbage loops
    │   ├── dsp.py                   # Librosa feature extraction & key/BPM/mood estimators
    │   ├── embedder.py              # Local MERT transformer encoder & segment extractors
    │   └── recommender.py           # Strict mood penalty gates & multi-seed playlist averaging
    │
    ├── api/
    │   ├── routers.py               # FastAPI routers & PCA 2D coordinates projection engine
    │   └── schemas.py               # Pydantic schemas & regex URL validation rules
    │
    └── ui/
        └── templates/
            └── index.html           # Zinc-themed HTML5 Dashboard (Canvas space map)
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have `ffmpeg` installed on your system path.

### 2. Installation
Clone the project and install all requirements in a virtual environment:
```powershell
# Create & activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Start the Server
```powershell
python server.py
```
Open your web browser and navigate to `http://localhost:8000/` to interact with the visual timbral space canvas and explore highly accurate mood-aware recommendations.

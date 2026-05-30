# AI Music Vibe & Similarity Architecture

This document describes the architectural framework, pipelines, and data flow for computing and searching music similarity representations using self-supervised deep learning on raw audio streams.

---

## 1. System Architecture

Below is the design representation of the processing flows:

```mermaid
graph TD
    Client[Client Browser / App] -->|1. GET /| UI[Minimalist Shadcn UI Dashboard]
    Client -->|2. POST /ingest| API[FastAPI Server]
    Client -->|3. POST /ingest/file| API
    Client -->|4. GET /projection| API
    Client -->|5. POST /recommend| API
    Client -->|6. POST /recommend/playlist| API
    
    subgraph Ingestion Pipeline (Dynamic High-Reliability Mode)
        API -->|2.1 Full Stream Ingest| YTDL[yt-dlp Full Audio Stream]
        API -->|3.1 Multipart Ingest| SaveFile[Local WAV File]
        YTDL -->|2.2 Save| SaveFile
        
        SaveFile -->|Load once at 24kHz Mono| LoadAudio[Full Waveform Tensor]
        LoadAudio -->|5s Hop Hop Energy Evaluation| ActiveDetect[Loudest 30s Segment Detector]
        
        ActiveDetect -->|Isolated Loudest 30s Segment| MERT[MERT-v1-95M Neural Encoder]
        ActiveDetect -->|Isolated Loudest 30s Segment| DSP[DSP Extraction Layer]
        
        DSP -->|Chroma Vector 12-D| KeyEngine[Krumhansl-Schmuckler Key Profiler]
        DSP -->|Librosa Beat Track| TempoStabilizer[Octave Tempo Stabilizer]
        
        MERT -->|1024-D Float Vector| LockWrite[Safe Write Lock]
        KeyEngine -->|Accurate Major/Minor Key Name| LockWrite
        TempoStabilizer -->|Outlier-Corrected BPM| LockWrite
        
        LockWrite -->|Commit| VDB[(In-Memory VECTOR_DATABASE)]
        LockWrite -->|Commit| MDB[(In-Memory METADATA_DATABASE)]
        API -->|Try-Finally| Cleanup[Robust Garbage-Collected File Cleanup]
    end
    
    subgraph Coordinate Projection Engine
        API -->|4.1 Read lock check| VDB
        VDB -->|4.2 Stack vectors| StackProj[np.vstack Matrix]
        StackProj -->|4.3 PCA fit_transform| PCA[Real-Time 2D PCA Coordinates]
        PCA -->|4.4 Coordinate Min-Max Scale| API
    end
    
    subgraph Recommendation Pipeline (Hybrid Vectorized Search)
        API -->|5.1 /recommend| ReadSingle[Read Single Vector]
        API -->|6.1 /recommend/playlist| ReadMulti[Average Multiple Seed Vectors]
        ReadSingle -->|Single-Pass Cosine Similarity| MatrixMult[Vectorized Cosine Similarity]
        ReadMulti -->|Single-Pass Cosine Similarity| MatrixMult
        
        MatrixMult -->|75% Weight| Hybrid[Hybrid Scoring Engine]
        API -->|Extract DSP Features| DSPAlign[Extract BPM & Energy]
        DSPAlign -->|Gaussian Tempo/Energy Decay| AcousticScore[Acoustic Similarity 25%]
        AcousticScore -->|25% Weight| Hybrid
        
        Hybrid -->|Sort & Limit| API
    end

    style Hybrid fill:#10b981,stroke:#047857,stroke-width:2px,color:#fafafa
    style AcousticScore fill:#f59e0b,stroke:#b45309,stroke-width:2px,color:#fafafa
    style VDB fill:#18181b,stroke:#27272a,stroke-width:2px,color:#fafafa
    style MDB fill:#18181b,stroke:#27272a,stroke-width:2px,color:#fafafa
    style UI fill:#fafafa,stroke:#27272a,stroke-width:2px,color:#18181b
```

### Component Breakdown

1. **API / Routing Gateway (FastAPI):** Exposes HTTP endpoints for dual-path ingestion, 2D coordinates projection, single-track nearest neighbor similarity, multi-seed combined vibe recommendation, and root Shadcn UI dashboard serving.
2. **Audio Extraction Module (`yt-dlp` + `ffmpeg`):** Pulls down the complete raw audio stream from YouTube URLs to eliminate arbitrary truncation and intro silence issues.
3. **Dynamic Loudest-Segment Isolation Pipeline:** Loads the full audio wave at 24kHz and dynamically evaluates RMS energy across 30-second windows with a 5-second overlapping hop size. The segment with the **highest RMS energy** (representing the chorus or primary groove) is isolated as the profile seed. This cleanly filters out silent intros, talking, sound effects, and ambient noises.
4. **Digital Signal Processing Layer (`librosa`):** Works directly on the isolated active window:
   - **Krumhansl-Schmuckler Key Profiler**: Computes a 12-class chromagram pitch energy distribution and calculates the Pearson correlation coefficient against standard major and minor key templates. The transposition with the highest correlation is selected as the accurate key (e.g. `C Minor` instead of simple `C`).
   - **Octave Tempo Stabilizer**: Dynamically scale beat-tracked tempo/BPM results by doubling or halving outliers outside standard range boundaries (`55-190 BPM`) to correct double-tracking octave errors.
   - **Timbral & Spectral Properties**: Measures spectral centroid (timbral brightness) and zero-crossing rate (noisiness).
5. **Neural Encoder & Multimodal API Layer (Twelve Labs Marengo 3.0 / MERT-v1-95M):** Integrates dual-engine capability. If configured, it leverages **Twelve Labs' Marengo 3.0 Multimodal Embedding API** (512-D vectors), yielding state-of-the-art semantic alignments and deep emotion/valence/mood understanding mapped directly to a shared latent space. In offline or local fallback scenarios, it utilizes the **MERT-v1-95M model** (1024-D vectors), averaging the last four transformer layers for optimal timbral/harmonic captures. Includes automatic database schema auto-migrations to prevent dimensions mismatch crashes when switching engines.
6. **Vector Space Indexing Layer & Multiplicative Hybrid Recommendation Engine:** Executes high-performance localized similarity matching. Rather than using standard additive weights (which can easily be dominated by timbral similarities), it implements a **Multiplicative Acoustic Penalty Gate**. It scales the semantic cosine similarity by explicit Gaussian tempo (BPM) and dynamic energy compatibility multipliers. If either the tempo or energy profiles are highly divergent, the score is heavily suppressed (pushed to near-zero), ensuring that slow, quiet, or sad tracks are never recommended alongside fast, high-energy tracks. Also performs real-time Principal Component Analysis (PCA) projections (from 512-D or 1024-D down to 2-D coordinates) for interactive canvas rendering.

---

## 2. Core Dependencies & Prerequisites

The execution layer requires the system to have `ffmpeg` installed natively on the system path to process raw audio multiplexing.

### Python Requirements (`requirements.txt`)
```text
fastapi>=0.110.0
uvicorn>=0.28.0
yt-dlp>=2024.03.15
librosa>=0.10.1
soundfile>=0.12.1
transformers>=4.38.2
torch>=2.6.0
numpy>=1.26.4
scikit-learn>=1.4.1
python-multipart>=0.0.9
```

---

## 3. Core API Endpoints

### 1. Serve Shadcn UI
* **GET** `/`
* Serves a highly minimalist and professional zinc-based dashboard. Includes real-time log consoles, Drag & Drop uploads, an interactive 2D canvas map, and full acoustic profiler panels.

### 2. Stream Audio Ingestion
* **POST** `/ingest`
* Request Body:
```json
{
  "youtube_url": "https://www.youtube.com/watch?v=4NRXx6U8ABQ",
  "track_id": "optional_id",
  "title": "optional_title"
}
```
* **Dynamic Auto-Extraction**: Omitted fields are automatically fetched from YouTube flat metadata (Video ID used for `track_id`, sanitized title for `title`).

### 3. File Upload Ingestion
* **POST** `/ingest/file`
* Content-Type: `multipart/form-data`
* Form parameters:
  - `track_id`: (string) alphanumeric unique identifier.
  - `title`: (string) title details.
  - `file`: (binary payload) WAV or MP3 audio stream.

### 4. Fetch 2D Vibe Coordinates
* **GET** `/projection`
* Computes real-time PCA maps for coordinates rendering on the UI canvas, scaled to standard `[0,1]` ranges.

### 5. Multi-Seed Recommendation Vibe
* **POST** `/recommend/playlist`
* Request Body:
```json
{
  "seed_tracks": ["blinding_lights", "save_your_tears"],
  "limit": 5
}
```
* Averages the embeddings of all seeds and outputs the closest nearest neighbors representing the shared vibe profile.

---

## 4. Execution Workflow & Verification

Run these manual validation requests sequentially against the server:

### Step 1: Ingest Initial Base Track
```bash
curl -X POST "http://localhost:8000/ingest" \
     -H "Content-Type: application/json" \
     -d '{
       "youtube_url": "https://www.youtube.com/watch?v=4NRXx6U8ABQ"
     }'
```

### Step 2: Trigger Vector Recommendation Queue Matching
```bash
curl -X POST "http://localhost:8000/recommend" \
     -H "Content-Type: application/json" \
     -d '{
       "track_id": "4NRXx6U8ABQ",
       "limit": 3
     }'
```

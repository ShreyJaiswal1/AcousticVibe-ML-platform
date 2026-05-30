import os, sys, uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

print("Loading heavy frameworks (PyTorch, Transformers, Librosa) on Windows...")
sys.stdout.flush()

from src.api.routers import router as api_router
from src.core.db import load_databases

app = FastAPI(title="AcousticVibe-ML Engine")

static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "ui", "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")
app.include_router(api_router)

@app.on_event("startup")
def startup_event():
    load_databases()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

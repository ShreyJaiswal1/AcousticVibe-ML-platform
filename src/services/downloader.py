import os, re, gc, time, uuid, tempfile, yt_dlp

def sanitize_track_id(track_id: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_-]', '_', track_id)

def robust_cleanup(file_path: str):
    if os.path.exists(file_path):
        gc.collect()
        for _ in range(5):
            try:
                os.remove(file_path)
                return
            except Exception:
                time.sleep(0.1)
                gc.collect()

def fetch_youtube_metadata(youtube_url: str) -> dict:
    ydl_opts = {'quiet': True, 'no_warnings': True, 'extract_flat': True}
    if os.getenv("FFMPEG_PATH"):
        ydl_opts['ffmpeg_location'] = os.getenv("FFMPEG_PATH")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
        title = info.get("title", "")
        title = re.sub(r'\s*[\(\[][oO]fficial\s*([vV]ideo|[aA]udio|/?[vV])[\]\)]\s*', '', title).strip()
        return {"track_id": info.get("id"), "title": title}

def extract_raw_audio(youtube_url: str, track_id: str) -> str:
    out = os.path.join(tempfile.gettempdir(), f"temp_mert_{sanitize_track_id(track_id)}_{uuid.uuid4().hex[:8]}")
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'wav', 'preferredquality': '192'}],
        'outtmpl': f"{out}.%(ext)s",
        'quiet': True,
        'no_warnings': True,
        'http_headers': {'User-Agent': 'Mozilla/5.0'}
    }
    if os.getenv("FFMPEG_PATH"):
        ydl_opts['ffmpeg_location'] = os.getenv("FFMPEG_PATH")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([youtube_url])
    return f"{out}.wav"

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional

class IngestRequest(BaseModel):
    youtube_url: str = Field(...)
    track_id: Optional[str] = Field(None, max_length=100, pattern=r'^[a-zA-Z0-9_-]+$')
    title: Optional[str] = Field(None, max_length=200)

    @field_validator('youtube_url')
    @classmethod
    def validate_youtube_url(cls, v: str) -> str:
        if not (v.startswith("http://") or v.startswith("https://")):
            raise ValueError("URL must start with http:// or https://")
        if "youtube.com" not in v and "youtu.be" not in v:
            raise ValueError("URL must be a valid YouTube link")
        return v

class RecommendRequest(BaseModel):
    track_id: str = Field(..., min_length=1)
    limit: int = Field(5, ge=1, le=100)

class PlaylistRequest(BaseModel):
    seed_tracks: List[str] = Field(...)
    limit: int = Field(10, ge=1, le=100)

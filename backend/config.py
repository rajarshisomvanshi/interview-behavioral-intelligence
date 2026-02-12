from pydantic_settings import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    # App Settings
    API_V1_STR: str = "/api"
    PROJECT_NAME: str = "Interview Intelligence System"
    
    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "backend" / "data"
    USERS_DIR: Path = DATA_DIR / "users"
    SESSIONS_DIR: Path = DATA_DIR / "sessions"
    
    # AI Models
    LLM_MODEL_ID: str = "Qwen/Qwen2.5-3B-Instruct" 
    VLM_MODEL_ID: str = "openbmb/MiniCPM-V-4_5"
    YOLO_MODEL: str = "yolov8n.pt"
    
    # Audio
    WHISPER_MODEL_SIZE: str = "large-v3"
    USE_GPU: bool = True
    
    # Video
    VIDEO_FPS: int = 15
    
    # Hugging Face
    HF_TOKEN: str = ""

    model_config = {
        "env_file": ".env",
        "extra": "ignore"
    }

settings = Settings()

# Ensure directories exist
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.USERS_DIR.mkdir(parents=True, exist_ok=True)
settings.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

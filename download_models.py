
import logging
from faster_whisper import WhisperModel
from backend.config import settings
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_models():
    logger.info("Downloading Whisper Model (large-v3)...")
    try:
        model = WhisperModel(settings.WHISPER_MODEL_SIZE, device="cpu", compute_type="int8", download_root=settings.DATA_DIR / "models" / "whisper")
        logger.info("Whisper Model downloaded.")
    except Exception as e:
        logger.error(f"Failed to download Whisper model: {e}")

    logger.info(f"Downloading LLM ({settings.LLM_MODEL_ID})...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(settings.LLM_MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(settings.LLM_MODEL_ID)
        logger.info("LLM downloaded.")
    except Exception as e:
        logger.error(f"Failed to download LLM: {e}")

    logger.info(f"Downloading VLM ({settings.VLM_MODEL_ID})...")
    try:
        model = AutoModel.from_pretrained(settings.VLM_MODEL_ID, trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(settings.VLM_MODEL_ID, trust_remote_code=True)
        logger.info("VLM downloaded.")
    except Exception as e:
        logger.error(f"Failed to download VLM: {e}")
        
    logger.info("Downloading YOLOv8 model...")
    try:
        from ultralytics import YOLO
        model = YOLO(settings.YOLO_MODEL)
        logger.info("YOLOv8 downloaded.")
    except Exception as e:
        logger.error(f"Failed to download YOLO: {e}")

if __name__ == "__main__":
    download_models()

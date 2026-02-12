
import logging
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from backend.config import settings

logger = logging.getLogger(__name__)

class VLMService:
    def __init__(self):
        self.model_id = settings.VLM_MODEL_ID
        self.device = "cuda" if settings.USE_GPU and torch.cuda.is_available() else "cpu"
        
        logger.info(f"Initializing VLM Service with {self.model_id} on {self.device}")
        
        try:
            self.model = AutoModel.from_pretrained(
                self.model_id, 
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            # Monkeypatch for transformers compatibility
            if not hasattr(self.model, 'all_tied_weights_keys'):
                self.model.all_tied_weights_keys = []
                
            if self.device == "cuda":
                self.model = self.model.to("cuda")
                
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, 
                trust_remote_code=True
            )
            self.model.eval()
                
            logger.info("VLM Service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize VLM Service: {e}")
            raise

    def analyze_image(self, image: Image.Image, prompt: str = "Describe this image in detail.") -> str:
        msgs = [{'role': 'user', 'content': image}, {'role': 'user', 'content': prompt}]
        
        try:
            res = self.model.chat(
                image=None,
                msgs=msgs,
                tokenizer=self.tokenizer,
                sampling=True,
                temperature=0.7
            )
            return res
        except Exception as e:
            logger.error(f"VLM Analysis Failed: {e}")
            return "Error analyzing image."

vlm_service = None

def get_vlm_service():
    global vlm_service
    if vlm_service is None:
        vlm_service = VLMService()
    return vlm_service

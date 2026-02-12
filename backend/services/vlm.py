
import logging
import torch
import os
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from backend.config import settings
from huggingface_hub import login

logger = logging.getLogger(__name__)

class VLMService:
    def __init__(self):
        self.model_id = settings.VLM_MODEL_ID
        self.device = "cuda" if settings.USE_GPU and torch.cuda.is_available() else "cpu"
        
        # Login to HF if token provided
        hf_token = os.getenv("HF_TOKEN") or settings.HF_TOKEN
        if hf_token:
            logger.info("Logging into Hugging Face Hub")
            login(token=hf_token)
        
        logger.info(f"Initializing VLM Service with {self.model_id} on {self.device}")
        
        try:
            # Load model in FP16 for GPU
            load_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32
            }
            
            self.model = AutoModel.from_pretrained(self.model_id, **load_kwargs)
            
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

            # Attempt torch.compile for optimization
            try:
                if self.device == "cuda" and hasattr(torch, "compile"):
                    logger.info("Attempting torch.compile for VLM model...")
                    # Inductor backend is generally best for RTX 4090
                    self.model = torch.compile(self.model)
                    logger.info("torch.compile successful")
            except Exception as e:
                logger.warning(f"torch.compile failed (skipping): {e}")
                
            logger.info("VLM Service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize VLM Service: {e}")
            raise

    def analyze_image(self, image: Image.Image, prompt: str = "Describe this image in detail.") -> str:
        """Analyze a single image."""
        msgs = [{'role': 'user', 'content': image}, {'role': 'user', 'content': prompt}]
        
        try:
            with torch.cuda.amp.autocast() if self.device == "cuda" else torch.no_grad():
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

    def analyze_batch(self, images: list[Image.Image], prompt: str = "Observe the candidate in these frames and describe behavior.") -> str:
        """Analyze a batch of frames to understand temporal behavior."""
        # MiniCPM-V 4.5 supports multiple images in one prompt
        content = []
        for img in images:
            content.append(img)
        content.append(prompt)
        
        msgs = [{'role': 'user', 'content': content}]
        
        try:
            with torch.cuda.amp.autocast() if self.device == "cuda" else torch.no_grad():
                res = self.model.chat(
                    image=None,
                    msgs=msgs,
                    tokenizer=self.tokenizer,
                    sampling=True,
                    temperature=0.7
                )
            return res
        except Exception as e:
            logger.error(f"VLM Batch Analysis Failed: {e}")
            return "Error in batch visual analysis."

vlm_service = None

def get_vlm_service():
    global vlm_service
    if vlm_service is None:
        vlm_service = VLMService()
    return vlm_service


import logging
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from backend.config import settings

logger = logging.getLogger(__name__)

class LLMService:
    def __init__(self):
        self.model_id = settings.LLM_MODEL_ID
        self.device = "cuda" if settings.USE_GPU and torch.cuda.is_available() else "cpu"
        
        logger.info(f"Initializing LLM Service with {self.model_id} on {self.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype="auto",
                device_map="auto" if self.device == "cuda" else None
            )
            if self.device == "cpu":
                self.model.to("cpu")
                
            logger.info("LLM Service initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize LLM Service: {e}")
            raise

    def generate_response(self, prompt: str, max_new_tokens: int = 512, temperature: float = 0.7) -> str:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        generated_ids = self.model.generate(
            model_inputs.input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response

# Lazy initialization or explicit?
# Global instance could be heavy on import.
# Let's use a singleton pattern or initialize in main app startup.
llm_service = None

def get_llm_service():
    global llm_service
    if llm_service is None:
        llm_service = LLMService()
    return llm_service

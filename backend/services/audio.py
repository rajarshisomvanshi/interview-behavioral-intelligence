
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from backend.config import settings
from backend.api.schemas import TranscriptSegment, SpeakerLabel

logger = logging.getLogger(__name__)

try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    FASTER_WHISPER_AVAILABLE = False
    try:
        import whisper
        WHISPER_AVAILABLE = True
    except ImportError:
        WHISPER_AVAILABLE = False
        logging.warning("Neither faster-whisper nor whisper installed")

class AudioService:
    """
    Speech-to-text transcription with word-level timestamps.
    """
    
    def __init__(self, model_size: str = None):
        """
        Initialize transcriber.
        """
        model_size = model_size or settings.WHISPER_MODEL_SIZE
        
        if settings.USE_GPU:
            device = "cuda"
            compute_type = "float16"
        else:
            device = "cpu"
            compute_type = "int8"

        if FASTER_WHISPER_AVAILABLE:
            # Use faster-whisper for optimized inference
            self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type
            )
            self.use_faster_whisper = True
            logger.info(f"Initialized Transcriber with faster-whisper ({model_size}, {device})")
            
        elif WHISPER_AVAILABLE:
            # Use standard whisper
            self.model = whisper.load_model(model_size, device=device)
            self.use_faster_whisper = False
            logger.info(f"Initialized Transcriber with whisper ({model_size}, {device})")
            
        else:
            raise ImportError("Neither faster-whisper nor whisper available")
            
    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None
    ) -> Dict:
        """
        Transcribe audio file with word-level timestamps.
        """
        logger.info(f"Transcribing audio: {audio_path}")
        
        if self.use_faster_whisper:
            words, detected_lang = self._transcribe_faster_whisper(audio_path, language)
        else:
            words, detected_lang = self._transcribe_whisper(audio_path, language)
            
        return {
            "words": words,
            "language": detected_lang
        }
            
    def _transcribe_faster_whisper(
        self,
        audio_path: Path,
        language: Optional[str]
    ) -> Tuple[List[Dict], str]:
        """Transcribe using faster-whisper"""
        segments, info = self.model.transcribe(
            str(audio_path),
            language=language,
            word_timestamps=True
        )
        
        detected_lang = info.language
        logger.info(f"Detected language: {detected_lang} (probability: {info.language_probability})")
        
        words = []
        for segment in segments:
            if hasattr(segment, 'words') and segment.words:
                for word in segment.words:
                    words.append({
                        'word': word.word.strip(),
                        'start': word.start,
                        'end': word.end,
                        'probability': word.probability
                    })
                    
        return words, detected_lang
        
    def _transcribe_whisper(
        self,
        audio_path: Path,
        language: Optional[str]
    ) -> Tuple[List[Dict], str]:
        """Transcribe using standard whisper"""
        result = self.model.transcribe(
            str(audio_path),
            language=language,
            word_timestamps=True
        )
        
        detected_lang = result.get('language', 'en')
        
        words = []
        for segment in result.get('segments', []):
            if 'words' in segment:
                for word_info in segment['words']:
                    words.append({
                        'word': word_info['word'].strip(),
                        'start': word_info['start'],
                        'end': word_info['end'],
                        'probability': word_info.get('probability', 1.0)
                    })
                    
        return words, detected_lang
        
    def create_transcript_segments(self, words: List[Dict]) -> List[TranscriptSegment]:
        """
        Convert raw words to TranscriptSegment objects.
        Simple logic for now: just map words. Diarization can be added later.
        """
        segments = []
        for w in words:
            start_ms = int(w['start'] * 1000)
            end_ms = int(w['end'] * 1000)
            segments.append(TranscriptSegment(
                timestamp_ms=start_ms,
                text=w['word'],
                word=w['word'], # Redundant but matches schema
                start_ms=start_ms,
                end_ms=end_ms,
                confidence=w['probability'],
                speaker=SpeakerLabel.UNKNOWN # Default
            ))
        return segments

# Singleton instance
try:
    audio_service = AudioService()
except Exception as e:
    logger.error(f"Failed to initialize AudioService: {e}")
    audio_service = None

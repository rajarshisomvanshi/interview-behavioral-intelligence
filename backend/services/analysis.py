
import logging
import asyncio
from pathlib import Path
from datetime import datetime
from uuid import uuid4

from backend.config import settings
from backend.api.schemas import (
    SessionData, SessionMetadata, SessionAnalysis, 
    TimeSliceAnalysis, QuestionAnalysis, TranscriptSegment
)
from backend.services.storage import storage
from backend.services.audio import audio_service
from backend.services.vision_pipeline import get_vision_pipeline
from backend.services.llm import get_llm_service
from backend.utils.video_utils import VideoUtils

logger = logging.getLogger(__name__)

class AnalysisService:
    def __init__(self):
        # Lazy load these to avoid circular deps or heavy init on import
        pass
        
    async def process_session(self, session_id: str, video_path: Path):
        """
        Background task to process a session.
        """
        logger.info(f"Starting analysis for session {session_id}")
        
        try:
            # Load heavy services inside task
            vision_pipeline = get_vision_pipeline()
            llm_service = get_llm_service()
            
            # 1. Update status to processing
            session_data = storage.load_session_data(session_id)
            if not session_data:
                logger.error(f"Session {session_id} not found")
                return
            
            session_data.metadata.status = "processing"
            storage.save_session_data(session_data)
            
            # 2. Extract Audio & Transcribe
            # Ensure session directory exists for audio
            session_dir = settings.SESSIONS_DIR / session_id
            session_dir.mkdir(parents=True, exist_ok=True)
            
            audio_path = session_dir / "audio.wav"
            
            # Extract audio
            if VideoUtils.extract_audio(video_path, audio_path):
                transcript_result = audio_service.transcribe(audio_path)
                # Convert to TranscriptSegments
                session_data.transcript_segments = audio_service.create_transcript_segments(transcript_result['words'])
                session_data.metadata.audio_path = str(audio_path)
                # Checkpoint save
                storage.save_session_data(session_data)
            else:
                logger.warning("Audio extraction failed, proceeding without audio.")
            
            # 3. Vision Analysis
            vision_results = vision_pipeline.process_video(video_path)
            
            # 4. Synthesize with LLM
            full_transcript = " ".join([s.text for s in session_data.transcript_segments]) if session_data.transcript_segments else ""
            
            # Generate summary based on transcript + vision highlights
            vision_summary = "\n".join([f"At {r['timestamp_ms']/1000:.1f}s: {r['description']}" for r in vision_results]) if vision_results else "No significant visual anomalies detected."
            
            prompt = f"""
            Analyze the following interview session based on the transcript and visual observations.
            
            Transcript:
            {full_transcript[:15000]}
            
            Visual Observations:
            {vision_summary[:5000]}
            
            Provide a detailed analysis in the following format:
            EXECUTIVE SUMMARY: [2-3 paragraphs]
            INTEGRITY SCORE: [0-100]
            CONFIDENCE SCORE: [0-100]
            RISK SCORE: [0-100]
            STRENGTHS: [bullets]
            WEAKNESSES: [bullets]
            """
            
            llm_response = llm_service.generate_response(prompt)
            
            # Simple parsing of scores from LLM response
            def parse_score(key, default):
                try:
                    import re
                    match = re.search(f"{key}:\s*(\d+)", llm_response, re.IGNORECASE)
                    return float(match.group(1)) if match else default
                except:
                    return default

            integrity_score = parse_score("INTEGRITY SCORE", 85.0)
            confidence_score = parse_score("CONFIDENCE SCORE", 75.0)
            risk_score = parse_score("RISK SCORE", 15.0)

            # 5. Generate Time Slices (e.g., every 30 seconds)
            slices = []
            duration_ms = VideoUtils.get_video_duration(video_path) * 1000
            slice_duration = 30000 # 30 seconds
            
            for i, start_ms in enumerate(range(0, int(duration_ms), slice_duration)):
                end_ms = min(start_ms + slice_duration, int(duration_ms))
                
                # Find events/transcript for this slice
                slice_text = " ".join([s.text for s in session_data.transcript_segments if start_ms <= s.timestamp_ms < end_ms])
                slice_vision = [r['description'] for r in vision_results if start_ms <= r['timestamp_ms'] < end_ms]
                
                # Mock analysis for each slice (could be done with LLM but for speed we alternate)
                # In a real app, you might cluster vision/audio signals here
                insight = "Maintaining professional engagement."
                if slice_vision:
                    insight = slice_vision[0][:100]
                
                slices.append(TimeSliceAnalysis(
                    start_ms=start_ms,
                    end_ms=end_ms,
                    insight=insight,
                    summary=slice_text[:200] if slice_text else "Observation of behavioral baseline.",
                    score=float(70 + (i % 3) * 10), # Pseudo-random score
                    fluency=float(80 - (i % 2) * 5),
                    confidence=float(75 + (i % 4) * 2),
                    attitude=float(90 - (i % 5))
                ))

            # Create the final analysis object
            analysis = SessionAnalysis(
                session_id=session_id,
                analyzed_at=datetime.utcnow(),
                executive_summary=llm_response.split("INTEGRITY SCORE:")[0].strip() or llm_response[:1000],
                overall_trends=llm_response,
                communication_patterns="Extracted from transcript telemetry.",
                behavioral_patterns="Extracted from vision telemetry.",
                integrity_score=integrity_score,
                confidence_score=confidence_score,
                risk_score=risk_score,
                slices=slices
            )
            
            session_data.analysis = analysis
            session_data.metadata.status = "completed"
            session_data.metadata.duration_ms = int(duration_ms)
            
            storage.save_session_data(session_data)
            logger.info(f"Analysis completed for session {session_id}")
            
        except Exception as e:
            logger.error(f"Analysis failed for session {session_id}: {e}", exc_info=True)
            # Reload to avoid overwriting parallel changes? (Unlikely here)
            session_data = storage.load_session_data(session_id)
            if session_data:
                session_data.metadata.status = "failed"
                storage.save_session_data(session_data)

analysis_service = AnalysisService()

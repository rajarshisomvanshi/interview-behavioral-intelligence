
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
        Background task to process a session with 2-minute segments and UPSC scoring.
        """
        logger.info(f"Starting upgraded analysis for session {session_id}")
        
        try:
            # Load services
            vision_pipeline = get_vision_pipeline()
            # audio_service is already imported at top level
            llm_service = get_llm_service()
            from backend.services.upsc_scoring import upsc_service
            
            # 1. Initialize
            session_data = storage.load_session_data(session_id)
            if not session_data:
                return
            
            def log_event(msg):
                logger.info(f"Session {session_id}: {msg}")
                if not hasattr(session_data, 'logs'):
                    session_data.logs = []
                session_data.logs.append(f"[{datetime.utcnow().strftime('%H:%M:%S')}] {msg}")
                storage.save_session_data(session_data)

            log_event("Initializing UPSC Interview Intelligence Pipeline...")
            session_data.metadata.status = "processing"
            session_data.analysis = SessionAnalysis(
                session_id=session_id,
                analyzed_at=datetime.utcnow()
            )
            storage.save_session_data(session_data)
            
            # 2. Split Video into 2-minute chunks
            session_dir = settings.SESSIONS_DIR / session_id
            chunks_dir = session_dir / "chunks"
            log_event("Segmenting video into 2-minute intervals...")
            chunks = VideoUtils.split_video_into_chunks(video_path, chunks_dir, segment_seconds=120)
            
            total_duration_s = VideoUtils.get_video_duration(video_path)
            session_data.metadata.duration_ms = int(total_duration_s * 1000)
            
            all_slices = []
            
            # 3. Process each chunk
            params = [
                "mental_alertness", "critical_power_of_assimilation", "clear_and_logical_exposition",
                "balance_of_judgment", "variety_and_depth_of_interest", "social_cohesion_and_leadership",
                "intellectual_integrity", "moral_integrity"
            ]
            
            for i, chunk_path in enumerate(chunks):
                start_s = i * 120
                end_s = min((i + 1) * 120, total_duration_s)
                segment_id = f"segment_{i:03d}"
                time_range = f"{int(start_s//60):02d}:{int(start_s%60):02d} - {int(end_s//60):02d}:{int(end_s%60):02d}"
                
                log_event(f"Processing Segment {i+1}/{len(chunks)} ({time_range})...")
                
                # A. Audio Transcription for chunk
                audio_chunk_path = chunks_dir / f"{segment_id}.wav"
                transcript_text = ""
                if VideoUtils.extract_audio(chunk_path, audio_chunk_path):
                    trans_res = audio_service.transcribe(audio_chunk_path)
                    transcript_text = " ".join([w['word'] for w in trans_res['words']])
                    
                    # Add to global transcript
                    chunk_segments = audio_service.create_transcript_segments(trans_res['words'])
                    # Offset timestamps
                    for s in chunk_segments:
                         s.timestamp_ms += int(start_s * 1000)
                         s.start_ms += int(start_s * 1000)
                         s.end_ms += int(start_s * 1000)
                    session_data.transcript_segments.extend(chunk_segments)
                
                # B. Visual Analysis (MiniCPM-V batch)
                log_event(f"Performing visual behavioral analysis for Segment {i+1}...")
                vision_results = vision_pipeline.process_video(chunk_path)
                visual_summary = "\n".join([f"- {r['description']}" for r in vision_results]) if vision_results else "No visual evidence detected."
                
                # C. UPSC Scoring for chunk
                log_event(f"Generating UPSC parameter scores for Segment {i+1}...")
                upsc_report = upsc_service.analyze_segment(transcript_text, visual_summary)
                
                # D. Create Slice
                slice_avg_score = sum([getattr(upsc_report, p).score for p in params]) / len(params) if upsc_report else 5.0
                
                slice_analysis = TimeSliceAnalysis(
                    segment_id=segment_id,
                    start_ms=int(start_s * 1000),
                    end_ms=int(end_s * 1000),
                    time_range=time_range,
                    transcript=transcript_text,
                    visual_behavior={"summary": visual_summary},
                    upsc_scores=upsc_report,
                    evidence=upsc_report.mental_alertness.transcript_evidence + upsc_report.mental_alertness.visual_evidence,
                    score=slice_avg_score * 10 # Scale to 100 for graph
                )
                
                all_slices.append(slice_analysis)
                session_data.analysis.slices = all_slices
                storage.save_session_data(session_data)
                
            # 4. Final Summary
            log_event("Synthesizing final interview summary report...")
            
            # Compute averages
            averages = {}
            for p in params:
                param_scores = [getattr(s.upsc_scores, p).score for s in all_slices if s.upsc_scores]
                averages[p] = sum(param_scores) / len(param_scores) if param_scores else 5.0
            
            session_data.analysis.upsc_averages = averages
            
            # Generate executive summary with LLM
            all_transcripts = "\n".join([f"[{s.time_range}] {s.transcript}" for s in all_slices])
            final_prompt = f"""
            Generate a final executive summary for an UPSC interview.
            Averages: {averages}
            Full Transcripts: {all_transcripts[:10000]}
            
            Output strictly in this format:
            STRENGTHS:
            - bullet points
            
            WEAKNESSES:
            - bullet points
            
            TRENDS:
            Detailed trend analysis.
            
            EXECUTIVE SUMMARY:
            Comprehensive final assessment.
            """
            final_res = llm_service.generate_response(final_prompt)
            
            # Simple division for summary fields
            session_data.analysis.executive_summary = final_res
            session_data.metadata.status = "completed"
            log_event("Interview analysis completed successfully.")
            
            storage.save_session_data(session_data)
            
        except Exception as e:
            logger.error(f"Analysis failed for session {session_id}: {e}", exc_info=True)
            session_data = storage.load_session_data(session_id)
            if session_data:
                if not hasattr(session_data, 'logs'): session_data.logs = []
                session_data.logs.append(f"[{datetime.utcnow().strftime('%H:%M:%S')}] ERROR: {str(e)}")
                session_data.metadata.status = "failed"
                storage.save_session_data(session_data)

analysis_service = AnalysisService()

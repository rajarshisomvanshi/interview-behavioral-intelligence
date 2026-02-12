"""
Interview Intelligence System - API Routes

API endpoints for session management and analysis.
"""

import uuid
import asyncio
from pathlib import Path
from typing import Optional, Dict
from fastapi import APIRouter, HTTPException, UploadFile, File, BackgroundTasks, Form, Header
from datetime import datetime
import logging
import traceback

from api.models import (
    SessionCreateRequest,
    SessionCreateResponse,
    AnalysisStatusResponse,
    AnalysisResultsResponse,
    TimelineDataResponse,
    ChatRequest,
    ChatResponse,
    SessionListResponse,
    SessionSummary,
    ForensicSignalsResponse,
    ForensicEventsResponse,
    ForensicScoresResponse,
    ForensicSignal,
    ForensicEvent,
    TranslationRequest,
    TranslationResponse,
    TimeSliceResponse
)
from core.schemas import SessionMetadata, SessionData, PersonIdentity, TimeSliceAnalysis, SessionAnalysis
from core.storage import storage
from core.timeline import UnifiedTimeline
from vision.pipeline import VisionPipeline
from audio.diarization import SpeakerDiarizer
from audio.transcription import Transcriber
from audio.segmentation import QuestionAnswerSegmenter
from fusion.aligner import TimelineAligner
from fusion.aggregator import SignalAggregator
from reasoning.analyzer import InterviewAnalyzer
from utils.video_utils import VideoUtils
from vision.clustering import FaceClusterer
from utils.report_generator import InterviewReportGenerator
from reasoning.master_report_generator import MasterReportGenerator
from config import settings

logger = logging.getLogger(__name__)

router = APIRouter()

# Debug logging setup
import os
DEBUG_LOG_FILE = "analysis_debug.log"
PERSISTENT_PROGRESS_LOG = "pipeline_progress.log"

def log_debug(message):
    try:
        with open(DEBUG_LOG_FILE, "a") as f:
            f.write(f"{datetime.utcnow()} - {message}\n")
    except Exception:
        pass # Don't block if logging fails

def log_persistent(session_id, message):
    try:
        with open(PERSISTENT_PROGRESS_LOG, "a") as f:
            f.write(f"{datetime.utcnow()} - [{session_id}] - {message}\n")
    except Exception:
        pass

# Removed import-time log_debug call to prevent hang during server start

# In-memory session status tracking (in production, use Redis or database)
session_status = {}


@router.post("/sessions", response_model=SessionCreateResponse)
async def create_session(request: SessionCreateRequest):
    """
    Create a new interview session.
    
    Returns upload paths for videos and audio.
    """
    # Generate session ID
    session_id = str(uuid.uuid4())
    
    # Create session metadata
    metadata = SessionMetadata(
        session_id=session_id,
        created_at=datetime.utcnow(),
        interviewee_name=request.interviewee_name,
        interviewee_id=request.interviewee_id,
        phone_video_path=str(settings.get_video_path(session_id, "phone")),
        cctv_video_path=str(settings.get_video_path(session_id, "cctv")),
        audio_path=str(settings.get_audio_path(session_id)),
        status="created"
    )
    
    # Create initial session data
    session_data = SessionData(metadata=metadata)
    storage.save_session_data(session_data)
    
    # Initialize status
    session_status[session_id] = {
        "status": "created",
        "progress": 0.0,
        "current_step": "Waiting for file uploads"
    }
    
    logger.info(f"Created session: {session_id}")
    
    return SessionCreateResponse(
        session_id=session_id,
        upload_urls={
            "phone_video": metadata.phone_video_path,
            "cctv_video": metadata.cctv_video_path,
            "audio": metadata.audio_path
        },
        created_at=metadata.created_at
    )


@router.post("/sessions/{session_id}/upload/phone-video")
async def upload_phone_video(session_id: str, file: UploadFile = File(...)):
    """Upload phone camera video"""
    video_path = settings.get_video_path(session_id, "phone")
    
    with open(video_path, "wb") as f:
        content = await file.read()
        f.write(content)
        
    logger.info(f"Uploaded phone video for session {session_id}")
    return {"status": "uploaded", "path": str(video_path)}


@router.post("/sessions/{session_id}/upload/cctv-video")
async def upload_cctv_video(session_id: str, file: UploadFile = File(...)):
    """Upload CCTV camera video"""
    video_path = settings.get_video_path(session_id, "cctv")
    
    with open(video_path, "wb") as f:
        content = await file.read()
        f.write(content)
        
    logger.info(f"Uploaded CCTV video for session {session_id}")
    return {"status": "uploaded", "path": str(video_path)}


@router.post("/sessions/{session_id}/upload/audio")
async def upload_audio(session_id: str, file: UploadFile = File(...)):
    """Upload audio file"""
    audio_path = settings.get_audio_path(session_id)
    
    with open(audio_path, "wb") as f:
        content = await file.read()
        f.write(content)
        
    logger.info(f"Uploaded audio for session {session_id}")
    return {"status": "uploaded", "path": str(audio_path)}


@router.post("/sessions/{session_id}/upload/single-file")
async def upload_single_file(session_id: str, file: UploadFile = File(...)):
    """
    Upload a single video file (MP4) that contains both video and audio.
    System will extract audio automatically.
    """
    # Save as phone/main video by default (can be used for both face and audio)
    # Ideally we save it as a "source" video
    source_video_path = settings.get_video_path(session_id, "source")
    
    with open(source_video_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    # Update metadata
    session_data = storage.load_session_data(session_id)
    if session_data:
        session_data.metadata.single_video_path = str(source_video_path)
        # Also set as phone video path for vision pipeline compatibility
        session_data.metadata.phone_video_path = str(source_video_path) 
        storage.save_session_data(session_data)
        
    logger.info(f"Uploaded source video for session {session_id}")
    logger.info(f"Uploaded source video for session {session_id}")
    return {"status": "uploaded", "path": str(source_video_path)}


@router.post("/analyze-quick")
async def analyze_quick(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    interviewee_name: str = Form(...),
    user_id: str = Form(...)
):
    """
    Quick analysis endpoint: Upload video -> Create Session -> Start Analysis.
    Returns a dashboard URL for tracking.
    """
    try:
        print(f"DEBUG: analyze_quick called for user: {user_id}", flush=True)
        log_debug(f"analyze_quick called for user: {user_id}")
        # 1. Create Session
        session_id = str(uuid.uuid4())
        metadata = SessionMetadata(
            session_id=session_id,
            created_at=datetime.utcnow(),
            interviewee_name=interviewee_name,
            user_id=user_id,
            status="created",
            audio_path=str(settings.get_audio_path(session_id))
        )
        
        # 2. Save Video (as single source)
        # Ensure directories exist
        settings.get_session_dir(session_id)
        
        video_path = settings.get_video_path(session_id, "source")
        with open(video_path, "wb") as f:
            content = await file.read()
            f.write(content)
            
        # Update metadata paths
        metadata.single_video_path = str(video_path)
        metadata.phone_video_path = str(video_path) # Default to phone path for pipeline
        metadata.audio_path = str(settings.get_audio_path(session_id))
        
        # Save initial data
        session_data = SessionData(metadata=metadata)
        storage.save_session_data(session_data)
        
        # Initialize status tracking
        session_status[session_id] = {
            "status": "created",
            "progress": 0.0,
            "current_step": "Video uploaded",
            "user_id": user_id
        }
        
        logger.info(f"Quick analysis started for session {session_id} (User: {user_id})")
        
        # 3. Trigger Background Analysis
        print(f"DEBUG: Adding background task for session {session_id}", flush=True)
        background_tasks.add_task(run_analysis, session_id)
        
        # 4. Return Dashboard URL
        return {
            "session_id": session_id,
            "status": "processing",
            "dashboard_url": f"/dashboard/{session_id}",
            "message": "Analysis started successfully"
        }
    except Exception as e:
        logger.error(f"Error in analyze_quick: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/sessions/{session_id}/analyze")
async def trigger_analysis(session_id: str, background_tasks: BackgroundTasks):
    """
    Trigger analysis for a session.
    
    Runs analysis in background and returns immediately.
    """
    # Check if session exists
    session_data = storage.load_session_data(session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")
        
    # Check what files we have
    single_video_path = session_data.metadata.single_video_path
    phone_video_path = session_data.metadata.phone_video_path
    
    if single_video_path and Path(single_video_path).exists():
        # Single file flow: We need to extract audio first
        pass
    elif not phone_video_path or not Path(phone_video_path).exists():
        # Missing video (checking fallback/legacy path)
        raise HTTPException(status_code=400, detail="Missing video files")
        
    # Start analysis in background
    background_tasks.add_task(run_analysis, session_id)
    
    # Update status
    session_status[session_id] = {
        "status": "processing",
        "progress": 0.0,
        "current_step": "Starting analysis"
    }
    
    logger.info(f"Triggered analysis for session {session_id}")
    return {"status": "processing", "session_id": session_id}


def run_analysis(session_id: str):
    """
    Run complete UPSC Interview Behavioral analysis pipeline (Chunk-based).
    """
    try:
        from reasoning.chatbot import InterviewChatbot
        from PIL import Image
        import cv2
        chatbot = InterviewChatbot()
        
        logger.info(f"Starting UPSC analysis for session {session_id}")
        log_persistent(session_id, "UPSC Analysis started")
        
        # Load session data
        session_data = storage.load_session_data(session_id)
        if not session_data:
            raise Exception("Session data not found")
            
        metadata = session_data.metadata
        metadata.status = "processing"
        storage.save_session_data(session_data)
        
        source_video = Path(metadata.single_video_path or metadata.phone_video_path)
        if not source_video.exists():
            raise Exception(f"Video file not found: {source_video}")
            
        # 1. Video Segmentation (2-minute chunks)
        session_dir = settings.get_session_dir(session_id)
        chunks_dir = session_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        
        session_status[session_id] = {
            "status": "processing",
            "progress": 0.05,
            "current_step": "Segmenting video into 2-minute chunks",
            "slices": []
        }
        
        chunks = VideoUtils.split_video_chunks(source_video, chunks_dir, segment_seconds=120)
        num_chunks = len(chunks)
        logger.info(f"Split video into {num_chunks} chunks")
        
        # 2. Initialize Pipeline Modules (Load Once)
        session_status[session_id].update({"progress": 0.1, "current_step": "Initializing AI models (RTX 4090 Optimized)"})
        
        vision_pipeline = VisionPipeline()
        transcriber = Transcriber()
        diarizer = SpeakerDiarizer()
        analyzer = InterviewAnalyzer()
        
        all_slices = []
        full_transcript = []
        
        # 3. Progressive Processing
        for i, chunk_path in enumerate(chunks):
            chunk_index = i + 1
            start_ms = i * 120000
            end_ms = start_ms + VideoUtils.get_video_duration_ms(chunk_path)
            
            logger.info(f"Processing chunk {chunk_index}/{num_chunks}: {chunk_path}")
            session_status[session_id].update({
                "progress": 0.1 + (0.8 * (i / num_chunks)),
                "current_step": f"Analyzing Segment {chunk_index}/{num_chunks}"
            })
            
            # A. Audio Extraction & Transcription
            chunk_audio = chunks_dir / f"chunk_{i:03d}.wav"
            VideoUtils.extract_audio(chunk_path, chunk_audio)
            
            # Diarization & Transcription
            speaker_segments = diarizer.diarize(chunk_audio)
            labeled_segments = diarizer.label_speakers(speaker_segments)
            trans_result = transcriber.transcribe(chunk_audio)
            
            # Align (note: adjustment needed for chunk timestamps)
            chunk_words = trans_result["words"]
            for w in chunk_words:
                w['start'] += (start_ms / 1000.0)
                w['end'] += (start_ms / 1000.0)
                
            chunk_transcript = transcriber.align_with_diarization(chunk_words, labeled_segments)
            full_transcript.extend(chunk_transcript)
            
            # B. Vision Analysis (MiniCPM)
            # Sample frames (1 FPS)
            cap = cv2.VideoCapture(str(chunk_path))
            frames = []
            frame_count = 0
            fps = cap.get(cv2.CAP_PROP_FPS)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                if frame_count % int(fps) == 0:
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                frame_count += 1
            cap.release()
            
            # Visual Behavior via VLM
            vlm_prompt = """Observe the candidate's facial expressions, eye contact, and posture. 
            Identify shifts in energy, nervous gestures, or changes in professional demeanor. 
            Be specific about visual cues."""
            visual_behavior = vision_pipeline.vlm_analyzer.analyze_batch(frames[:10], prompt=vlm_prompt) if vision_pipeline.vlm_analyzer else "Visual analysis unavailable."
            
            # C. UPSC Scoring
            transcript_text = " ".join([s.text for s in chunk_transcript])
            upsc_context = f"TRANSCRIPT segment:\n{transcript_text}\n\nVISUAL behavior:\n{visual_behavior}"
            upsc_results = analyzer.analyze_upsc_parameters(upsc_context)
            
            # Calculate aggregate score for slice
            avg_score = sum(p.score for p in upsc_results.values()) / len(upsc_results) if upsc_results else 5.0
            
            # D. Create Slice Object
            new_slice = TimeSliceAnalysis(
                start_ms=start_ms,
                end_ms=end_ms,
                insight=f"Segment {chunk_index} Analysis Complete",
                score=avg_score * 10, # Scale to 100
                summary=visual_behavior[:200] + "...",
                behavioral_analysis=visual_behavior,
                upsc_scores=upsc_results
            )
            all_slices.append(new_slice)
            
            # Update progressive status
            current_status_slices = session_status[session_id].get("slices", [])
            current_status_slices.append(new_slice.model_dump())
            session_status[session_id]["slices"] = current_status_slices
            
            # Save interim data
            if session_data.analysis is None:
                session_data.analysis = SessionAnalysis(
                    session_id=session_id, analyzed_at=datetime.utcnow()
                )
            session_data.analysis.slices = all_slices
            storage.save_session_data(session_data)
            
        # 4. Final Summary & Trends
        session_status[session_id].update({"progress": 0.95, "current_step": "Synthesizing executive summary and UPSC trends"})
        
        # Generate final report using analyzer
        analysis_final = analyzer.analyze_session(
            session_id, 
            [], # Q&A pairs can be extracted here if needed
            VideoUtils.get_video_duration_ms(source_video),
            transcript_segments=full_transcript,
            slices=[s.model_dump() for s in all_slices]
        )
        
        session_data.analysis = analysis_final
        session_data.metadata.status = "completed"
        storage.save_session_data(session_data)
        storage.save_analysis(session_id, analysis_final)
        
        # Persistent JSON for Chatbot
        chatbot.save_interview_json(session_id, analysis_final)
        
        # Final status update
        session_status[session_id].update({
            "status": "completed",
            "progress": 1.0,
            "current_step": "Analysis complete. UPSC Report generated."
        })
        log_persistent(session_id, "UPSC Analysis complete")
        
    except Exception as e:
        logger.error(f"UPSC Analysis failed for session {session_id}: {e}")
        traceback.print_exc()
        session_status[session_id] = {
            "status": "failed",
            "progress": 0.0,
            "current_step": "Analysis failed",
            "error_message": str(e)
        }
        log_debug(f"run_analysis failed for {session_id}: {e}")
        log_debug(traceback.format_exc())


@router.get("/sessions/{session_id}/status", response_model=AnalysisStatusResponse)
async def get_analysis_status(session_id: str):
    """Get analysis status for a session"""
    if session_id not in session_status:
        print(f"DEBUG: Session {session_id} not in memory")
        # Check if status exists in storage (for restored or interrupted sessions)
        try:
            session_data = storage.load_session_data(session_id)
            print(f"DEBUG: load_session_data returned: {session_data is not None}")
        except Exception as e:
            print(f"DEBUG: load_session_data failed: {e}")
            session_data = None
            
        if session_data:
            # If it was processing but not in memory, it implies interruption
            status = session_data.metadata.status
            error_message = None
            
            if status == "processing":
                status = "failed"
                error_message = "Analysis interrupted by server restart"
            
            slices = []
            if session_data.analysis and session_data.analysis.slices:
                slices = [s.model_dump() for s in session_data.analysis.slices]
                
            return AnalysisStatusResponse(
                session_id=session_id,
                status=status,
                progress=1.0 if status == "completed" else 0.0,
                current_step="Restored from storage",
                error_message=error_message,
                slices=slices
            )
        
        # Detail the path searched for debugging
        data_path = settings.get_session_data_path(session_id)
        raise HTTPException(
            status_code=404, 
            detail=f"Session not found. Searched path: {data_path}"
        )
        
    status_info = session_status[session_id]
    
    return AnalysisStatusResponse(
        session_id=session_id,
        status=status_info["status"],
        progress=status_info.get("progress"),
        current_step=status_info.get("current_step"),
        error_message=status_info.get("error_message"),
        slices=status_info.get("slices")
    )


@router.get("/sessions/{session_id}/results", response_model=AnalysisResultsResponse)
async def get_analysis_results(session_id: str):
    """Get analysis results for a session"""
    # Load analysis
    analysis = storage.load_analysis(session_id)
    
    # Check if session data has interim analysis
    session_data = storage.load_session_data(session_id)
    
    if not analysis and session_data and session_data.analysis:
        # Use interim analysis from session_data
        analysis = session_data.analysis
    
    if not analysis:
        if session_data and session_data.metadata.status == "failed":
             raise HTTPException(status_code=400, detail="Analysis failed for this session")
        # If processing, maybe return partial? 
        # But allow 404 if truly nothing is there
        raise HTTPException(status_code=404, detail="Analysis results not found")
        
    # Load session data for metadata
    session_data = storage.load_session_data(session_id)
    
    return AnalysisResultsResponse(
        session_id=session_id,
        analyzed_at=analysis.analyzed_at,
        question_count=len(analysis.question_analyses),
        session_duration_ms=session_data.metadata.duration_ms or 0,
        executive_summary=analysis.executive_summary,
        download_url=f"/sessions/{session_id}/download/analysis",
        slices=[
            TimeSliceResponse(
                start_ms=s.start_ms,
                end_ms=s.end_ms,
                insight=s.insight,
                score=s.score,
                summary=s.summary,
                scene_description=s.scene_description,
                dialogue=s.dialogue,
                behavioral_analysis=s.behavioral_analysis
            ) for s in analysis.slices
        ] if hasattr(analysis, "slices") and analysis.slices else [],
        qa_pairs=session_data.question_answer_pairs if session_data.question_answer_pairs else []
    )


@router.get("/sessions/{session_id}/download/analysis-report")
async def download_analysis_report(session_id: str):
    """Download the generated Markdown report"""
    report_path = settings.get_session_dir(session_id) / "analysis_report.md"
    
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not found. Has the analysis completed?")
        
    from fastapi.responses import FileResponse
    return FileResponse(
        path=report_path,
        filename=f"interview_analysis_{session_id}.md",
        media_type="text/markdown"
    )


@router.get("/videos/{session_id}/{filename}")
async def serve_video(session_id: str, filename: str, range_header: Optional[str] = Header(None, alias="Range")):
    """Serve video with partial content (Range) support for seeking"""
    video_path = settings.get_session_dir(session_id) / filename
    
    if not video_path.exists():
        # Fallback to alternative filenames
        for alt_name in ["source_video.mp4", "phone_video.mp4", "video.mp4"]:
            alt_path = settings.get_session_dir(session_id) / alt_name
            if alt_path.exists():
                video_path = alt_path
                break
        else:
            raise HTTPException(status_code=404, detail="Video not found")
        
    file_size = video_path.stat().st_size
    
    if range_header:
        start, end = 0, file_size - 1
        range_str = range_header.replace("bytes=", "")
        parts = range_str.split("-")
        
        if parts[0]:
            start = int(parts[0])
        if len(parts) > 1 and parts[1]:
            end = int(parts[1])
            
        # Ensure bounds
        start = max(0, min(start, file_size - 1))
        end = max(start, min(end, file_size - 1))
        
        chunk_size = (end - start) + 1
        
        def iter_file():
            with open(video_path, "rb") as f:
                f.seek(start)
                remaining = chunk_size
                while remaining > 0:
                    chunk = f.read(min(remaining, 1024 * 1024)) # 1MB chunks
                    if not chunk:
                        break
                    yield chunk
                    remaining -= len(chunk)
                    
        from fastapi.responses import StreamingResponse
        return StreamingResponse(
            iter_file(),
            status_code=206,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(chunk_size),
                "Content-Type": "video/mp4",
            }
        )
    
    from fastapi.responses import FileResponse
    return FileResponse(video_path, media_type="video/mp4")


@router.get("/sessions/{session_id}/timeline", response_model=TimelineDataResponse)
async def get_timeline_data(session_id: str):
    """Get timeline data for a session"""
    session_data = storage.load_session_data(session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")
        
    # Reconstruct timeline from session data
    timeline = UnifiedTimeline()
    if session_data.face_signals:
        timeline.add_events(session_data.face_signals)
    if session_data.body_signals:
        timeline.add_events(session_data.body_signals)
    if session_data.audio_signals:
        timeline.add_events(session_data.audio_signals)
        
    return TimelineDataResponse(
        session_id=session_id,
        duration_ms=timeline.get_duration_ms(),
        event_counts=timeline.get_event_counts_by_type(),
        download_url=f"/sessions/{session_id}/download/timeline"
    )


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, keep_analysis: bool = False):
    """Delete a session"""
    success = storage.delete_session(session_id, keep_analysis=keep_analysis)
    
    if not success:
        raise HTTPException(status_code=404, detail="Session not found")
        
    # Remove from status tracking
    if session_id in session_status:
        del session_status[session_id]
        
    return {"status": "deleted", "session_id": session_id}


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions():
    """List all interview sessions"""
    try:
        session_ids = storage.list_sessions()
        summaries = []
        
        for sid in session_ids:
            try:
                # Load metadata
                metadata = storage.get_session_metadata(sid)
                if not metadata:
                    continue

                # Use in-memory status if available (more up-to-date)
                current_status = metadata.status
                if sid in session_status:
                    current_status = session_status[sid]["status"]
                elif current_status == "processing":
                     # If it says processing but not in memory, it was interrupted
                     current_status = "failed"
                    
                # Try to load analysis for scores
                analysis = storage.load_analysis(sid)
                
                # Fallback: check session_data if analysis file missing
                if not analysis:
                     full_session = storage.load_session_data(sid)
                     if full_session and full_session.analysis:
                         analysis = full_session.analysis

                summary = SessionSummary(
                    session_id=sid,
                    interviewee_name=metadata.interviewee_name,
                    created_at=metadata.created_at,
                    status=current_status,
                    executive_summary=analysis.executive_summary if analysis else None,
                    integrity_score=analysis.integrity_score if analysis and hasattr(analysis, 'integrity_score') else None,
                    confidence_score=analysis.confidence_score if analysis and hasattr(analysis, 'confidence_score') else None,
                    risk_score=analysis.risk_score if analysis and hasattr(analysis, 'risk_score') else None
                )
                summaries.append(summary)
            except Exception as e:
                logger.error(f"Error listing session {sid}: {e}")
                continue
            
        # Sort by date desc
        summaries.sort(key=lambda x: x.created_at, reverse=True)
        
        return SessionListResponse(sessions=summaries)
    except Exception as e:
        logger.error(f"Error listing sessions: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/sessions/{session_id}/chat", response_model=ChatResponse)
async def chat_with_session(session_id: str, request: ChatRequest):
    """Chat with the AI about a specific session"""
    try:
        # 1. Try to load final analysis results
        analysis = storage.load_analysis(session_id)
        
        # 2. Fallback to interim analysis in session data if final isn't ready
        if not analysis:
            session_data = storage.load_session_data(session_id)
            if session_data and session_data.analysis:
                analysis = session_data.analysis
        
        if not analysis or (not analysis.slices and not analysis.executive_summary):
            # Check if session exists at all
            if not storage.load_session_data(session_id):
                raise HTTPException(status_code=404, detail="Session not found")
            raise HTTPException(status_code=400, detail="Analysis hasn't started yet. Please wait for the first results to appear.")
            
        # Initialize analyzer
        analyzer = InterviewAnalyzer()
        
        # Generate response
        response_text = analyzer.chat_with_context(analysis, request.message, request.history)
        
        return ChatResponse(response=response_text)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chat: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/translate", response_model=TranslationResponse)
async def translate_text(request: TranslationRequest):
    """Translate text to target language (default: Hindi)"""
    try:
        analyzer = InterviewAnalyzer()
        translated = analyzer.translate_text(request.text, request.target_language)
        return TranslationResponse(translated_text=translated)
    except Exception as e:
        logger.error(f"Error in translation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# --- New Forensic Modular Endpoints ---

@router.get("/sessions/{session_id}/signals", response_model=ForensicSignalsResponse)
async def get_forensic_signals(session_id: str, signal_type: Optional[str] = None):
    """Get granular forensic signal vectors for a session"""
    session_data = storage.load_session_data(session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")
        
    signals = []
    
    # Process Face Signals
    if not signal_type or signal_type == "face":
        for s in session_data.face_signals:
            if s.landmarks:
                signals.append(ForensicSignal(
                    timestamp_ms=s.timestamp_ms,
                    signal_type="face_mesh",
                    values={"landmarks_count": float(len(s.landmarks))}, # Simplified for now
                    confidence=s.confidence
                ))
            if s.emotions:
                signals.append(ForensicSignal(
                    timestamp_ms=s.timestamp_ms,
                    signal_type="face_emotions",
                    values=s.emotions,
                    confidence=s.confidence
                ))

    # Process Audio Signals
    if not signal_type or signal_type == "audio":
        for s in session_data.audio_signals:
            signals.append(ForensicSignal(
                timestamp_ms=s.timestamp_ms,
                signal_type="audio_telemetry",
                values={
                    "pitch_hz": s.pitch_hz or 0.0,
                    "energy_db": s.energy_db or 0.0,
                    "speech_rate_wpm": s.speech_rate_wpm or 0.0
                },
                confidence=s.confidence
            ))

    return ForensicSignalsResponse(session_id=session_id, signals=signals)


@router.get("/sessions/{session_id}/events", response_model=ForensicEventsResponse)
async def get_forensic_events(session_id: str):
    """Get semantic forensic events detected in the session"""
    session_data = storage.load_session_data(session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")
        
    events = []
    
    # Extract posture shifts from body signals
    for s in session_data.body_signals:
        if s.posture_shift_detected:
            events.append(ForensicEvent(
                start_ms=s.timestamp_ms,
                end_ms=s.timestamp_ms + (s.duration_ms or 1000),
                event_type="postural_shift",
                description="Significant change in candidate posture detected.",
                severity=0.7,
                metadata={"torso_angle": str(s.torso_angle)}
            ))
            
    # Extract pauses from audio
    for s in session_data.audio_signals:
        if s.pause_detected:
            events.append(ForensicEvent(
                start_ms=s.timestamp_ms,
                end_ms=s.timestamp_ms + (s.pause_duration_ms or 500),
                event_type="hesitation_pause",
                description="Long silent pause detected in response.",
                severity=0.5,
                metadata={"duration_ms": str(s.pause_duration_ms)}
            ))

    return ForensicEventsResponse(session_id=session_id, events=events)


@router.get("/sessions/{session_id}/scores/forensic", response_model=ForensicScoresResponse)
async def get_forensic_scores(session_id: str):
    """Get weighted forensic scores for a session"""
    session_data = storage.load_session_data(session_id)
    if not session_data or not session_data.analysis:
        raise HTTPException(status_code=404, detail="Analysis results not found")
        
    analysis = session_data.analysis
    
    scores = {
        "integrity_score": analysis.integrity_score,
        "confidence_score": analysis.confidence_score,
        "risk_score": analysis.risk_score
    }
    
    # Default mock weights (in future, these can be dynamic)
    weights = {
        "visual_weight": 0.4,
        "vocal_weight": 0.3,
        "linguistic_weight": 0.3
    }
    
    return ForensicScoresResponse(
        session_id=session_id,
        scores=scores,
        weights_used=weights,
        recalculated_at=datetime.utcnow()
    )


@router.post("/sessions/{session_id}/chat")
async def chat_with_interview(session_id: str, message: Dict[str, str]):
    """Chat about a specific interview using RAG."""
    from reasoning.chatbot import InterviewChatbot
    bot = InterviewChatbot()
    
    user_msg = message.get("message")
    if not user_msg:
        raise HTTPException(status_code=400, detail="Missing message")
        
    response = bot.chat(session_id, user_msg)
    return {"response": response}

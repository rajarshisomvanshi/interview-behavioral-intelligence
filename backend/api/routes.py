
import shutil
import uuid
import logging
from typing import List, Optional
from datetime import datetime
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks, Body
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.config import settings
from backend.services.storage import storage
from backend.services.analysis import analysis_service
from backend.services.llm import get_llm_service
from backend.api.schemas import SessionMetadata, SessionData

logger = logging.getLogger(__name__)

router = APIRouter()

class ChatRequest(BaseModel):
    message: str
    history: List[dict] = []

class TranslationRequest(BaseModel):
    text: str
    target_language: str

@router.post("/analyze-quick")
async def analyze_quick(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    interviewee_name: str = Form("Unknown Candidate"),
    user_id: str = Form("user_default")
):
    """
    Upload video for analysis.
    """
    session_id = str(uuid.uuid4())
    logger.info(f"Received upload request for session {session_id}")
    
    # Create session directory
    session_dir = settings.SESSIONS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    
    # Save uploaded video
    # Standardize filename for frontend
    video_path = session_dir / "source_video.mp4"
    
    try:
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.error(f"Failed to save video: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save video: {e}")
        
    # Create initial session metadata
    metadata = SessionMetadata(
        session_id=session_id,
        created_at=datetime.utcnow(),
        user_id=user_id,
        interviewee_name=interviewee_name,
        status="processing",
        audio_path="", 
        phone_video_path=str(video_path)
    )
    
    session_data = SessionData(metadata=metadata)
    storage.save_session_data(session_data)
    
    # Trigger background analysis
    background_tasks.add_task(analysis_service.process_session, session_id, video_path)
    
    return {
        "session_id": session_id,
        "dashboard_url": f"/dashboard/{session_id}",
        "message": "Analysis started successfully"
    }

@router.get("/sessions")
async def get_sessions():
    """List all sessions"""
    sessions = []
    session_ids = storage.list_sessions()
    for session_id in session_ids:
        meta = storage.get_session_metadata(session_id)
        if meta:
            sessions.append(meta)
    
    # Sort by created_at desc
    sessions.sort(key=lambda x: x.created_at, reverse=True)
    return {"sessions": sessions}

@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session details"""
    data = storage.load_session_data(session_id)
    if not data:
        raise HTTPException(status_code=404, detail="Session not found")
    return data

@router.get("/sessions/{session_id}/results")
async def get_session_results(session_id: str):
    """Get full analysis results"""
    data = storage.load_session_data(session_id)
    if not data:
        raise HTTPException(status_code=404, detail="Session not found")
    return data

@router.get("/sessions/{session_id}/status")
async def get_session_status(session_id: str):
    """Get status"""
    meta = storage.get_session_metadata(session_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": meta.status}

@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session"""
    success = storage.delete_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail="Session not found or could not be deleted")
    return {"message": "Session deleted successfully"}

@router.get("/videos/{session_id}/{filename}")
async def get_video(session_id: str, filename: str):
    """Serve session video"""
    video_path = settings.SESSIONS_DIR / session_id / filename
    if not video_path.exists():
        # Fallback to source_video.mp4 or video.mp4 if filename mismatch
        for alt_name in ["source_video.mp4", "video.mp4"]:
            alt_path = settings.SESSIONS_DIR / session_id / alt_name
            if alt_path.exists():
                return FileResponse(alt_path)
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(video_path)

@router.post("/sessions/{session_id}/chat")
async def chat_with_session(session_id: str, request: ChatRequest):
    """Chat about the session using RAG-style retrieval from segments."""
    data = storage.load_session_data(session_id)
    if not data:
        raise HTTPException(status_code=404, detail="Session not found")
        
    # RAG: Find relevant segments based on query
    # Simple keyword search or semantic search if we had embeddings
    # For now, let's include the summary and up to 3 most relevant segments by keyword
    
    segments_context = ""
    if data.analysis and data.analysis.slices:
        # Simple relevance heuristic: segments where keywords match
        query_words = set(request.message.lower().split())
        relevant_slices = []
        for s in data.analysis.slices:
            if any(w in s.transcript.lower() or w in str(s.upsc_scores).lower() for w in query_words):
                relevant_slices.append(s)
        
        # Take top 3 or just first 3 if all are relevant
        relevant_slices = relevant_slices[:3] if relevant_slices else data.analysis.slices[:2]
        
        for s in relevant_slices:
            segments_context += f"--- SEGMENT {s.time_range} ---\n"
            segments_context += f"Transcript: {s.transcript}\n"
            if s.upsc_scores:
                segments_context += f"UPSC Feedback: {s.upsc_scores.overall_summary}\n"
            segments_context += "\n"

    executive_summary = data.analysis.executive_summary if data.analysis else "Analysis in progress."
    
    llm = get_llm_service()
    
    # Construct history
    history_str = ""
    for msg in request.history[-5:]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        history_str += f"{role.capitalize()}: {content}\n"
        
    prompt = f"""
    You are an expert UPSC Interview Analyst. 
    Answer questions based ONLY on the following interview data. 
    Do not hallucinate facts not present in the context.
    
    EXECUTIVE SUMMARY:
    {executive_summary}
    
    RELEVANT SEGMENTS:
    {segments_context}
    
    CONVERSATION HISTORY:
    {history_str}
    
    USER QUESTION: {request.message}
    
    RESPONSE:
    """
    
    response = llm.generate_response(prompt)
    return {"response": response}

@router.post("/translate")
async def translate(request: TranslationRequest):
    """Translate text"""
    llm = get_llm_service()
    prompt = f"Translate the following text to {request.target_language}. Return only the translated text.\n\n{request.text}"
    response = llm.generate_response(prompt)
    return {"translated_text": response}


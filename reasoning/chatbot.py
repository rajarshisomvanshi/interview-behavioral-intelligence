"""
UPSC Chatbot Module - RAG-style retrieval over interview segments.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
from config import settings
from reasoning.analyzer import InterviewAnalyzer
from core.schemas import SessionAnalysis

logger = logging.getLogger(__name__)

class InterviewChatbot:
    def __init__(self):
        self.analyzer = InterviewAnalyzer()
        self.interviews_dir = Path("storage/interviews")
        self.chat_history_dir = Path("storage/chat_history")
        
        self.interviews_dir.mkdir(parents=True, exist_ok=True)
        self.chat_history_dir.mkdir(parents=True, exist_ok=True)

    def save_interview_json(self, session_id: str, analysis: SessionAnalysis):
        """Save final interview analysis to persistent storage."""
        file_path = self.interviews_dir / f"{session_id}.json"
        with open(file_path, "w") as f:
            f.write(analysis.model_dump_json(indent=2))
        logger.info(f"Saved interview JSON to {file_path}")

    def get_interview_analysis(self, session_id: str) -> Optional[SessionAnalysis]:
        """Load interview analysis from storage."""
        file_path = self.interviews_dir / f"{session_id}.json"
        if not file_path.exists():
            return None
        
        with open(file_path, "r") as f:
            data = json.load(f)
            return SessionAnalysis.model_validate(data)

    def chat(self, session_id: str, user_message: str) -> str:
        """Chat about a specific interview using RAG principles."""
        analysis = self.get_interview_analysis(session_id)
        if not analysis:
            return "Interview analysis not found. Please ensure analysis is complete."
        
        # 1. RAG: Retrieve relevant segments
        keywords = set(user_message.lower().split())
        relevant_slices = []
        for s in analysis.slices:
            combined_text = (s.insight + " " + s.summary + " " + (s.behavioral_analysis or "")).lower()
            if any(k in combined_text for k in keywords if len(k) > 3):
                relevant_slices.append(s)
        
        # 2. Build Context
        context_parts = []
        context_parts.append(f"CANDIDATE: {session_id}")
        context_parts.append(f"EXECUTIVE SUMMARY: {analysis.executive_summary}")
        
        if relevant_slices:
            context_parts.append("\nRELEVANT SEGMENTS FOUND:")
            for s in relevant_slices[:3]:
                context_parts.append(f"- Time: {s.start_ms/1000}s - {s.end_ms/1000}s")
                context_parts.append(f"  Insight: {s.insight}")
                context_parts.append(f"  Behavior: {s.behavioral_analysis}")
        
        context_text = "\n".join(context_parts)
        
        # 3. Load chat history
        history_path = self.chat_history_dir / f"{session_id}.json"
        history = []
        if history_path.exists():
            with open(history_path, "r") as f:
                history = json.load(f)
        
        # 4. Generate response via Analyzer
        prompt = f"""
        You are a helpful UPSC mentor chatting about a specific interview.
        Use the provided CONTEXT to answer the user's query accurately.
        If the information isn't in the context, say so gracefully.
        
        CONTEXT:
        {context_text}
        
        USER QUESTION:
        {user_message}
        """
        
        response = self.analyzer._call_llm(prompt)
        
        # Update history
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": response})
        
        with open(history_path, "w") as f:
            json.dump(history[-20:], f, indent=2)
            
        return response

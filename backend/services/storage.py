
import json
import shutil
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List
import logging

from backend.api.schemas import SessionData, SessionMetadata, SessionAnalysis
from backend.config import settings

logger = logging.getLogger(__name__)

class StorageManager:
    """
    Manages storage and retrieval of interview session data.
    """
    
    def __init__(self):
        """Initialize storage manager"""
        self.data_dir = settings.DATA_DIR
        self.sessions_dir = settings.SESSIONS_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        
    def _get_session_dir(self, session_id: str) -> Path:
        session_dir = self.sessions_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        return session_dir

    def get_session_data_path(self, session_id: str) -> Path:
        return self._get_session_dir(session_id) / "session_data.json"

    def get_analysis_path(self, session_id: str) -> Path:
        return self._get_session_dir(session_id) / "analysis.json"
        
    def save_session_data(self, session_data: SessionData) -> Path:
        """
        Save complete session data to JSON.
        """
        session_id = session_data.metadata.session_id
        output_path = self.get_session_data_path(session_id)
        
        # Convert to JSON
        data_dict = session_data.model_dump(mode='json')
        
        # Save to file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data_dict, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Saved session data to {output_path}")
        return output_path
    
    def load_session_data(self, session_id: str) -> Optional[SessionData]:
        """
        Load session data from JSON.
        """
        data_path = self.get_session_data_path(session_id)
        
        if not data_path.exists():
            logger.warning(f"Session data not found: {session_id}")
            return None
            
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                data_dict = json.load(f)
            return SessionData(**data_dict)
        except json.JSONDecodeError:
            logger.error(f"Corrupt session data JSON: {session_id}")
            return None
        except Exception as e:
            logger.error(f"Error loading session data {session_id}: {e}")
            return None
    
    def save_analysis(self, session_id: str, analysis: SessionAnalysis) -> Path:
        """
        Save analysis results to JSON.
        """
        output_path = self.get_analysis_path(session_id)
        
        # Convert to JSON
        analysis_dict = analysis.model_dump(mode='json')
        
        # Save to file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_dict, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Saved analysis to {output_path}")
        return output_path
    
    def load_analysis(self, session_id: str) -> Optional[SessionAnalysis]:
        """
        Load analysis results from JSON.
        """
        analysis_path = self.get_analysis_path(session_id)
        
        if not analysis_path.exists():
            logger.warning(f"Analysis not found: {session_id}")
            return None
            
        try:
            with open(analysis_path, 'r', encoding='utf-8') as f:
                analysis_dict = json.load(f)
            return SessionAnalysis(**analysis_dict)
        except json.JSONDecodeError:
            logger.error(f"Corrupt analysis JSON: {session_id}")
            return None
        except Exception as e:
            logger.error(f"Error loading analysis {session_id}: {e}")
            return None
            
    def list_sessions(self) -> List[str]:
        """
        List all session IDs.
        """
        if not self.sessions_dir.exists():
            return []
            
        return [d.name for d in self.sessions_dir.iterdir() if d.is_dir()]
    
    def get_session_metadata(self, session_id: str) -> Optional[SessionMetadata]:
        """
        Get session metadata without loading full session data.
        """
        data_path = self.get_session_data_path(session_id)
        
        if not data_path.exists():
            return None
            
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                data_dict = json.load(f)
            return SessionMetadata(**data_dict['metadata'])
        except Exception:
            return None

    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session and all associated data.
        """
        session_dir = self.sessions_dir / session_id
        if not session_dir.exists():
            return False
            
        try:
            shutil.rmtree(session_dir)
            logger.info(f"Deleted session directory: {session_dir}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete session {session_id}: {e}")
            return False

storage = StorageManager()


import asyncio
from pathlib import Path
from backend.services.analysis import analysis_service
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_analysis():
    session_id = "65d6deef-dfdd-4247-a715-47a73e1098fd"
    video_path = Path(f"backend/data/sessions/{session_id}/video.mp4")
    
    if not video_path.exists():
        logger.error(f"Video not found: {video_path}")
        return

    logger.info(f"Manually triggering analysis for session {session_id}...")
    await analysis_service.process_session(session_id, video_path)
    logger.info("Analysis task finished (check logs for success/failure).")

if __name__ == "__main__":
    asyncio.run(test_analysis())

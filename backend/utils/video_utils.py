
import subprocess
import logging
from pathlib import Path
from typing import List
from backend.config import settings

logger = logging.getLogger(__name__)

class VideoUtils:
    @staticmethod
    def extract_audio(video_path: Path, output_audio_path: Path) -> bool:
        """
        Extract audio from video file using ffmpeg.
        """
        try:
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-vn", # No video
                "-acodec", "pcm_s16le", # WAV format
                "-ar", "16000", # 16kHz
                "-ac", "1", # Mono
                str(output_audio_path)
            ]
            
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            logger.info(f"Extracted audio to {output_audio_path}")
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg failed: {e.stderr.decode()}")
            return False
            
    @staticmethod
    def get_video_duration(video_path: Path) -> float:
        """Get video duration in seconds."""
        try:
            cmd = [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path)
            ]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            return float(result.stdout)
        except Exception as e:
            logger.error(f"Failed to get video duration: {e}")
            return 0.0

    @staticmethod
    def split_video_into_chunks(video_path: Path, output_dir: Path, segment_seconds: int = 120) -> List[Path]:
        """
        Split video into chunks of specified length.
        """
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            output_pattern = str(output_dir / "segment_%03d.mp4")
            
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-c", "copy", # Faster splitting without re-encoding
                "-map", "0",
                "-segment_time", str(segment_seconds),
                "-f", "segment",
                "-reset_timestamps", "1",
                output_pattern
            ]
            
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Return list of generated files
            chunks = sorted(list(output_dir.glob("segment_*.mp4")))
            logger.info(f"Split video into {len(chunks)} chunks")
            return chunks
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to split video: {e.stderr.decode()}")
            return []


import cv2
import logging
import numpy as np
from pathlib import Path
from PIL import Image
from typing import List, Dict, Optional
from ultralytics import YOLO

from backend.config import settings
from backend.services.vlm import get_vlm_service
from backend.api.schemas import FaceSignal, TimeSliceAnalysis

logger = logging.getLogger(__name__)

class VisionPipeline:
    def __init__(self):
        # Initialize YOLOv8
        self.yolo = YOLO(settings.YOLO_MODEL)
        self.vlm_service = get_vlm_service()
        self.frame_skip = int(30 / 1) # Process 1 frame per second roughly? No, too slow.
        # Maybe process every 2 seconds for VLM.
        
    def process_video(self, video_path: Path) -> List[Dict]:
        """
        Process video to extract visual insights using YOLO and VLM.
        Processes roughly 1 frame per second.
        """
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        logger.info(f"Processing video: {video_path} (FPS: {fps})")
        
        results = []
        frame_idx = 0
        
        # Analyze a frame every 1 second
        analysis_interval_frames = int(fps) if fps > 0 else 30
        
        batch_frames = []
        batch_timestamps = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            timestamp_ms = int((frame_idx / fps) * 1000) if fps > 0 else frame_idx * 33
            
            if frame_idx % analysis_interval_frames == 0:
                # Convert to PIL
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                batch_frames.append(pil_image)
                batch_timestamps.append(timestamp_ms)
                
                # Process in batches of 5 frames (representing 5 seconds of footage)
                if len(batch_frames) >= 5:
                    description = self.vlm_service.analyze_batch(
                        batch_frames, 
                        prompt="""Analyze the candidate across these consecutive frames. 
                        Describe temporal shifts in:
                        1. Facial expressions (consistency of eye contact, micro-expressions)
                        2. Body language (posture stability, gestures)
                        3. Engagement trajectory.
                        Provide a concise behavioral synthesis."""
                    )
                    
                    results.append({
                        "timestamp_ms": batch_timestamps[0],
                        "description": description
                    })
                    logger.info(f"Analyzed visual batch at {batch_timestamps[0]}ms")
                    batch_frames = []
                    batch_timestamps = []
            
            frame_idx += 1
            
        # Process remaining
        if batch_frames:
            description = self.vlm_service.analyze_batch(batch_frames)
            results.append({
                "timestamp_ms": batch_timestamps[0],
                "description": description
            })

        cap.release()
        return results

vision_pipeline = None

def get_vision_pipeline():
    global vision_pipeline
    if vision_pipeline is None:
        vision_pipeline = VisionPipeline()
    return vision_pipeline

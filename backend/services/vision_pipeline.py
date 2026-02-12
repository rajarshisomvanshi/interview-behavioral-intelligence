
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
        Returns a list of analysis results per segment.
        """
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        
        logger.info(f"Processing video: {video_path} ({duration:.1f}s)")
        
        results = []
        frame_idx = 0
        
        # Analyze a frame every 5 seconds for VLM
        analysis_interval_frames = int(fps * 5) 
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            timestamp_ms = int((frame_idx / fps) * 1000)
            
            # 1. Object Detection (Every frame or every few frames?)
            # YOLO is fast, but better to skip some.
            if frame_idx % 10 == 0:
                 # Run YOLO to ensure person is present
                 # TODO: accumulate detection stats (presence, etc.)
                 pass

            # 2. VLM Analysis (Periodic)
            if frame_idx % analysis_interval_frames == 0:
                # Convert to PIL
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                
                # Check if person detects
                detections = self.yolo(frame, verbose=False)[0]
                person_detected = False
                for box in detections.boxes:
                    if int(box.cls) == 0: # Person class
                        person_detected = True
                        break
                
                if person_detected:
                    # Analyze with VLM
                    description = self.vlm_service.analyze_image(
                        pil_image, 
                        prompt="Describe the person's facial expression, body language, and the setting in detail."
                    )
                    
                    results.append({
                        "timestamp_ms": timestamp_ms,
                        "description": description
                    })
                    logger.info(f"Analyzed frame at {timestamp_ms}ms")
            
            frame_idx += 1
            
        cap.release()
        return results

vision_pipeline = None

def get_vision_pipeline():
    global vision_pipeline
    if vision_pipeline is None:
        vision_pipeline = VisionPipeline()
    return vision_pipeline

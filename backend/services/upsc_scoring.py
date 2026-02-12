
import logging
from typing import List, Dict, Optional
from pydantic import BaseModel, Field
from backend.services.llm import get_llm_service

logger = logging.getLogger(__name__)

class UPSCParameterScore(BaseModel):
    score: int = Field(..., ge=1, le=10)
    explanation: str
    transcript_evidence: List[str]
    visual_evidence: List[str]

class UPSCScoringReport(BaseModel):
    mental_alertness: UPSCParameterScore
    critical_power_of_assimilation: UPSCParameterScore
    clear_and_logical_exposition: UPSCParameterScore
    balance_of_judgment: UPSCParameterScore
    variety_and_depth_of_interest: UPSCParameterScore
    social_cohesion_and_leadership: UPSCParameterScore
    intellectual_integrity: UPSCParameterScore
    moral_integrity: UPSCParameterScore
    overall_summary: str

class UPSCScoringService:
    def __init__(self):
        self.llm = get_llm_service()
        self.parameters = [
            "Mental Alertness",
            "Critical Power of Assimilation",
            "Clear & Logical Exposition",
            "Balance of Judgment",
            "Variety & Depth of Interest",
            "Social Cohesion & Leadership",
            "Intellectual Integrity",
            "Moral Integrity"
        ]

    def analyze_segment(self, transcript: str, visual_behavior: str) -> UPSCScoringReport:
        """
        Analyze a 2-minute segment using LLM to score UPSC parameters.
        """
        prompt = f"""
        You are an expert UPSC Interviewer and Behavioral Analyst. 
        Analyze the following 2-minute interview segment based ONLY on the provided evidence.
        
        TRANSCRIPT:
        {transcript}
        
        VISUAL BEHAVIOR SUMMARY:
        {visual_behavior}
        
        Score the candidate on the following 8 UPSC parameters (Scale 1-10):
        1. Mental Alertness
        2. Critical Power of Assimilation
        3. Clear & Logical Exposition
        4. Balance of Judgment
        5. Variety & Depth of Interest
        6. Social Cohesion & Leadership
        7. Intellectual Integrity
        8. Moral Integrity
        
        STRICT RULES:
        - Every score must have an explanation.
        - Reference specific timestamps or quotes from transcript for 'transcript_evidence'.
        - Reference specific visual cues for 'visual_evidence'.
        - Avoid hallucinated psychological claims.
        - If evidence is missing for a parameter, give a neutral score (5) and note "Insufficient evidence in this segment".
        
        Return the analysis in a structured JSON format matching this structure:
        {{
            "mental_alertness": {{"score": 8, "explanation": "...", "transcript_evidence": ["..."], "visual_evidence": ["..."]}},
            ...
            "overall_summary": "..."
        }}
        """
        
        try:
            response = self.llm.generate_response(prompt)
            # We assume the LLM returns valid JSON or we wrap it in a parser.
            # For robustness, we check for JSON markers.
            import json
            import re
            
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                return UPSCScoringReport(**data)
            else:
                logger.error("LLM failed to return valid JSON for UPSC scoring")
                return self._get_fallback_report("LLM Error: Could not parse response.")
        except Exception as e:
            logger.error(f"UPSC Scoring failed: {e}")
            return self._get_fallback_report(f"Error: {str(e)}")

    def _get_fallback_report(self, message: str) -> UPSCScoringReport:
        fallback = UPSCParameterScore(score=5, explanation=message, transcript_evidence=[], visual_evidence=[])
        return UPSCScoringReport(
            mental_alertness=fallback,
            critical_power_of_assimilation=fallback,
            clear_and_logical_exposition=fallback,
            balance_of_judgment=fallback,
            variety_and_depth_of_interest=fallback,
            social_cohesion_and_leadership=fallback,
            intellectual_integrity=fallback,
            moral_integrity=fallback,
            overall_summary="Analysis pending or failed."
        )

upsc_service = UPSCScoringService()

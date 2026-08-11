import re
from typing import Tuple, Optional
from src.core.config import crisis_settings

class CrisisDetector:
    def __init__(self):
        # Compile a regex pattern to match any of the high-risk keywords
        # Using word boundaries (\b) to avoid matching partial words where possible, 
        # but since phrases can be multiple words, we just do a simple case-insensitive search.
        keywords = crisis_settings.get("high_risk_keywords", [])
        pattern_str = "|".join(re.escape(kw) for kw in keywords)
        self.pattern = re.compile(rf"\b({pattern_str})\b", re.IGNORECASE)
        
        self.fallback_responses = crisis_settings.get("fallback_responses", [])
        self.resources = crisis_settings.get("emergency_resources", [])

    def analyze(self, text: str) -> Tuple[bool, Optional[str]]:
        """
        Scans the input text for high-risk keywords.
        Returns a tuple: (is_crisis: bool, response: Optional[str])
        """
        if self.pattern.search(text):
            response = self._build_crisis_response()
            return True, response
        return False, None

    def _build_crisis_response(self) -> str:
        # Pick the first fallback response
        msg = self.fallback_responses[0] if self.fallback_responses else "Please seek professional help immediately."
        msg += "\n\n**Emergency Resources:**\n"
        for resource in self.resources:
            msg += f"- **{resource['name']}**: {resource['contact']} ({resource['available']})\n"
        return msg

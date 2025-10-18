"""JSON extraction verifier using JSON Schema validation"""

import json
import re
from typing import Dict, Any, Optional
from jsonschema import validate, ValidationError
from .schemas import get_schema


class JSONExtractionVerifier:
    """Verifier for JSON extraction task (SWDE)"""
    
    def __init__(self, vertical: str):
        """
        Args:
            vertical: One of ['university', 'restaurant', 'job']
        """
        self.vertical = vertical
        self.schema = get_schema(vertical)
    
    def verify(self, output: str, ground_truth: Optional[Dict[str, Any]] = None) -> bool:
        """
        Verify if the output is valid JSON conforming to schema
        
        Args:
            output: Model output string (should be JSON)
            ground_truth: Optional ground truth for consistency checks
            
        Returns:
            True if valid, False otherwise
        """
        try:
            # 1. Parse JSON
            data = self._extract_json(output)
            if data is None:
                return False
            
            # 2. Schema validation
            validate(instance=data, schema=self.schema)
            
            # 3. Field consistency checks (vertical-specific)
            if not self._check_consistency(data):
                return False
            
            # 4. Optional: ground truth matching
            if ground_truth is not None:
                if not self._match_ground_truth(data, ground_truth):
                    return False
            
            return True
            
        except (ValidationError, json.JSONDecodeError, ValueError):
            return False
    
    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract JSON from text (handle code blocks, extra text)"""
        # Try direct parse
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass
        
        # Try to extract from code block
        json_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
        matches = re.findall(json_pattern, text, re.DOTALL)
        if matches:
            try:
                return json.loads(matches[0])
            except json.JSONDecodeError:
                pass
        
        # Try to find JSON object in text
        brace_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        matches = re.findall(brace_pattern, text, re.DOTALL)
        for match in matches:
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue
        
        return None
    
    def _check_consistency(self, data: Dict[str, Any]) -> bool:
        """Vertical-specific consistency checks"""
        # University: no special checks for MVP-1
        if self.vertical == "university":
            return True
        
        # Restaurant: no special checks for MVP-1
        elif self.vertical == "restaurant":
            return True
        
        # Job: no special checks for MVP-1
        elif self.vertical == "job":
            return True
        
        return True
    
    def _match_ground_truth(self, data: Dict[str, Any], ground_truth: Dict[str, Any]) -> bool:
        """
        Check if extracted data matches ground truth
        For MVP-1: exact match on required fields
        """
        required_fields = self.schema.get("required", [])
        for field in required_fields:
            if field in ground_truth:
                # Normalize and compare
                pred_value = str(data.get(field, "")).strip().lower()
                true_value = str(ground_truth[field]).strip().lower()
                if pred_value != true_value:
                    return False
        return True


def verify_json_extraction(output: str, vertical: str, ground_truth: Optional[Dict] = None) -> bool:
    """Convenience function for verification"""
    verifier = JSONExtractionVerifier(vertical)
    return verifier.verify(output, ground_truth)


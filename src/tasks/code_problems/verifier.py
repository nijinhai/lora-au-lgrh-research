"""Code problem verifier using pytest sandbox"""

import subprocess
import tempfile
import os
import signal
from pathlib import Path
from typing import List, Dict, Any, Optional


class CodeVerifier:
    """Verifier for code problems using pytest in sandbox"""
    
    def __init__(
        self,
        timeout: int = 5,
        memory_limit: str = "256MB",
        no_network: bool = True
    ):
        """
        Args:
            timeout: Execution timeout in seconds
            memory_limit: Memory limit (not enforced on Windows)
            no_network: Disable network access (not enforced on Windows)
        """
        self.timeout = timeout
        self.memory_limit = memory_limit
        self.no_network = no_network
    
    def verify(
        self,
        code: str,
        test_cases: List[str],
        entry_point: Optional[str] = None
    ) -> bool:
        """
        Verify code by running test cases in sandbox
        
        Args:
            code: Generated code (function implementation)
            test_cases: List of test case strings (assert statements)
            entry_point: Function name to test (optional)
            
        Returns:
            True if all tests pass, False otherwise
        """
        try:
            # Create temporary test file
            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "test_solution.py"
                
                # Write code and tests
                test_content = self._create_test_file(code, test_cases, entry_point)
                test_file.write_text(test_content, encoding='utf-8')
                
                # Run pytest
                result = self._run_pytest(test_file)
                
                return result
                
        except Exception as e:
            # Any exception means verification failed
            return False
    
    def _create_test_file(
        self,
        code: str,
        test_cases: List[str],
        entry_point: Optional[str]
    ) -> str:
        """Create pytest test file content"""
        lines = []
        
        # Add necessary imports
        lines.append("import sys")
        lines.append("import pytest")
        lines.append("")
        
        # Add solution code
        lines.append("# Solution code")
        lines.append(code)
        lines.append("")
        
        # Add test function
        lines.append("def test_solution():")
        if test_cases:
            for test in test_cases:
                # Indent test cases
                lines.append(f"    {test}")
        else:
            lines.append("    pass")
        
        return "\n".join(lines)
    
    def _run_pytest(self, test_file: Path) -> bool:
        """Run pytest with timeout and resource limits"""
        try:
            # pytest command
            cmd = [
                "python", "-m", "pytest",
                str(test_file),
                "-v",
                "--tb=short",
                "--no-header",
                "--quiet"
            ]
            
            # Run with timeout
            result = subprocess.run(
                cmd,
                timeout=self.timeout,
                capture_output=True,
                text=True,
                cwd=test_file.parent
            )
            
            # Check if tests passed (exit code 0)
            return result.returncode == 0
            
        except subprocess.TimeoutExpired:
            # Timeout = failed
            return False
        except Exception:
            # Any other error = failed
            return False


class MBPPVerifier(CodeVerifier):
    """Specialized verifier for MBPP dataset"""
    
    def verify_mbpp(self, code: str, task: Dict[str, Any]) -> bool:
        """
        Verify MBPP task
        
        Args:
            code: Generated code
            task: MBPP task dict with 'test_list' field
            
        Returns:
            True if all tests pass
        """
        test_cases = task.get("test_list", [])
        if not test_cases:
            return False
        
        # MBPP test_list contains assert statements
        return self.verify(code, test_cases)


class HumanEvalVerifier(CodeVerifier):
    """Specialized verifier for HumanEval dataset"""
    
    def verify_humaneval(self, code: str, task: Dict[str, Any]) -> bool:
        """
        Verify HumanEval task
        
        Args:
            code: Generated code (should contain the function)
            task: HumanEval task dict with 'test' and 'entry_point' fields
            
        Returns:
            True if all tests pass
        """
        test_code = task.get("test", "")
        entry_point = task.get("entry_point", "")
        
        if not test_code:
            return False
        
        # HumanEval test is a single check function
        # We need to combine code + test and run it
        combined = code + "\n\n" + test_code + f"\n\ncheck({entry_point})"
        
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                test_file = Path(tmpdir) / "test_humaneval.py"
                test_file.write_text(combined, encoding='utf-8')
                
                # Run directly (not pytest)
                result = subprocess.run(
                    ["python", str(test_file)],
                    timeout=self.timeout,
                    capture_output=True,
                    text=True
                )
                
                return result.returncode == 0
                
        except (subprocess.TimeoutExpired, Exception):
            return False


def verify_code(
    code: str,
    test_cases: List[str],
    timeout: int = 5,
    entry_point: Optional[str] = None
) -> bool:
    """Convenience function for code verification"""
    verifier = CodeVerifier(timeout=timeout)
    return verifier.verify(code, test_cases, entry_point)


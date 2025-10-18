"""Active Attention: Two-phase forward with Top-k refinement"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple


class ActiveAttention:
    """
    Active Attention with coarse → refine two-phase forward
    
    Key features:
    - Coarse: Skip AU/L-GRH modules (shared weights)
    - Refine: Enable AU/L-GRH for Top-k selected tokens
    - Top-k selection based on surprise (NLL)
    - Hysteresis and minimum dwell time
    """
    
    def __init__(
        self,
        rho: float = 0.10,
        hysteresis_delta: float = 0.05,
        min_dwell_steps: int = 8,
    ):
        """
        Args:
            rho: Top-k ratio (e.g., 0.10 for 10%)
            hysteresis_delta: Hysteresis window size
            min_dwell_steps: Minimum steps to stay active
        """
        self.rho = rho
        self.hysteresis_delta = hysteresis_delta
        self.min_dwell_steps = min_dwell_steps
        
        # State tracking
        self.active_steps = {}  # Track how long each token has been active
        self.previously_active = {}  # Previous step's active state
    
    def compute_surprise(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute token-wise surprise (negative log-likelihood)
        
        e_i = -log p(token_i | context)
        
        Args:
            logits: [B, T, V]
            labels: [B, T]
            
        Returns:
            surprise: [B, T]
        """
        # Get log probabilities
        log_probs = torch.log_softmax(logits, dim=-1)  # [B, T, V]
        
        # Gather probabilities for ground truth tokens
        # log_probs[b, t, labels[b, t]]
        token_log_probs = log_probs.gather(
            dim=-1,
            index=labels.unsqueeze(-1)
        ).squeeze(-1)  # [B, T]
        
        # Surprise = -log p
        surprise = -token_log_probs
        
        return surprise
    
    def compute_topk_mask(
        self,
        surprise: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_hysteresis: bool = True,
    ) -> torch.Tensor:
        """
        Compute Top-k mask with hysteresis and minimum dwell time
        
        Args:
            surprise: [B, T] Token-wise surprise
            attention_mask: [B, T] Padding mask (1 for real tokens)
            use_hysteresis: Apply hysteresis logic
            
        Returns:
            mask: [B, T, 1] Boolean mask (True for refine positions)
        """
        B, T = surprise.shape
        device = surprise.device
        
        # Apply attention mask if provided
        if attention_mask is not None:
            # Mask out padding positions (set surprise to very low)
            surprise = surprise.masked_fill(~attention_mask.bool(), float('-inf'))
        
        # Compute thresholds
        if use_hysteresis:
            p_high = 1.0 - self.rho
            p_low = p_high - self.hysteresis_delta
            
            # Quantiles for hysteresis
            threshold_high = torch.quantile(surprise, p_high, dim=-1, keepdim=True)  # [B, 1]
            threshold_low = torch.quantile(surprise, p_low, dim=-1, keepdim=True)    # [B, 1]
        else:
            # Simple Top-k without hysteresis
            threshold = torch.quantile(surprise, 1.0 - self.rho, dim=-1, keepdim=True)
            threshold_high = threshold_low = threshold
        
        # Create mask
        mask = torch.zeros(B, T, dtype=torch.bool, device=device)
        
        # Apply hysteresis logic per sample
        for b in range(B):
            sample_key = f"sample_{b}"
            
            if use_hysteresis and sample_key in self.previously_active:
                # Get previous state
                prev_active = self.previously_active[sample_key]
                
                # Apply hysteresis
                for t in range(T):
                    if prev_active[t]:
                        # Previously active: use lower threshold (harder to turn off)
                        mask[b, t] = surprise[b, t] >= threshold_low[b]
                    else:
                        # Previously inactive: use higher threshold (harder to turn on)
                        mask[b, t] = surprise[b, t] >= threshold_high[b]
                
                # Apply minimum dwell time
                if sample_key not in self.active_steps:
                    self.active_steps[sample_key] = torch.zeros(T, dtype=torch.long, device=device)
                
                steps = self.active_steps[sample_key]
                for t in range(T):
                    if mask[b, t]:
                        steps[t] += 1
                    else:
                        steps[t] = 0
                    
                    # Force active if under minimum dwell
                    if steps[t] > 0 and steps[t] < self.min_dwell_steps:
                        mask[b, t] = True
            else:
                # First time or no hysteresis: simple threshold
                mask[b] = surprise[b] >= threshold_high[b]
            
            # Update tracking
            self.previously_active[sample_key] = mask[b].clone()
        
        # Ensure at least ρ fraction is selected
        actual_ratio = mask.float().mean(dim=1)  # [B]
        for b in range(B):
            if actual_ratio[b] < self.rho:
                # Select top-k by surprise
                k = max(1, int(self.rho * T))
                _, topk_indices = torch.topk(surprise[b], k)
                mask[b, topk_indices] = True
        
        return mask.unsqueeze(-1)  # [B, T, 1]
    
    def two_phase_forward(
        self,
        model,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        enable_refine: bool = True,
    ) -> Dict[str, Any]:
        """
        Two-phase forward: coarse → refine
        
        Args:
            model: Model with coarse/refine modes
            input_ids: [B, T]
            labels: [B, T]
            attention_mask: [B, T]
            enable_refine: Whether to do refinement (False for baseline)
            
        Returns:
            Dictionary with:
                - logits_final: [B, T, V]
                - logits_coarse: [B, T, V]
                - logits_refine: [B, T, V] (if refine enabled)
                - mask: [B, T, 1] (if refine enabled)
                - surprise: [B, T]
        """
        # Phase 1: Coarse forward
        outputs_coarse = model.forward_coarse(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        logits_coarse = outputs_coarse["logits"]
        
        # Compute surprise
        surprise = self.compute_surprise(logits_coarse, labels)
        
        result = {
            "logits_coarse": logits_coarse,
            "surprise": surprise,
        }
        
        if not enable_refine:
            # Baseline: no refinement
            result["logits_final"] = logits_coarse
            result["mask"] = None
            return result
        
        # Phase 2: Top-k selection and refinement
        mask = self.compute_topk_mask(surprise, attention_mask)
        
        # Refine forward (with AU/L-GRH)
        outputs_refine = model.forward_refine(
            input_ids=input_ids,
            attention_mask=attention_mask,
            refine_mask=mask,
        )
        logits_refine = outputs_refine["logits"]
        
        # Combine: logits_final = M ⊙ logits_refine + (1-M) ⊙ logits_coarse
        # mask shape: [B, T, 1], broadcast to [B, T, V]
        logits_final = mask * logits_refine + (~mask) * logits_coarse
        
        result.update({
            "logits_refine": logits_refine,
            "logits_final": logits_final,
            "mask": mask,
            "gating_ratio": mask.float().mean().item(),
        })
        
        return result
    
    def reset_state(self):
        """Reset tracking state (call at epoch/eval boundaries)"""
        self.active_steps.clear()
        self.previously_active.clear()


def compute_token_surprise(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    Standalone function to compute token surprise
    
    Args:
        logits: [B, T, V]
        labels: [B, T]
        
    Returns:
        surprise: [B, T]
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return -token_log_probs


def simple_topk_mask(
    surprise: torch.Tensor,
    ratio: float = 0.10,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Simple Top-k mask without hysteresis (for testing)
    
    Args:
        surprise: [B, T]
        ratio: Top-k ratio
        attention_mask: [B, T]
        
    Returns:
        mask: [B, T, 1]
    """
    B, T = surprise.shape
    
    if attention_mask is not None:
        surprise = surprise.masked_fill(~attention_mask.bool(), float('-inf'))
    
    k = max(1, int(ratio * T))
    threshold = torch.quantile(surprise, 1.0 - ratio, dim=-1, keepdim=True)
    mask = (surprise >= threshold).unsqueeze(-1)
    
    return mask


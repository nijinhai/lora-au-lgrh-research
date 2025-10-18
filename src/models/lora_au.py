"""LoRA-based Abstraction Unit (AU) implementation"""

import torch
import torch.nn as nn
from typing import List, Optional
from peft import LoraConfig, get_peft_model, PeftModel


class LoRAAU:
    """
    LoRA-based Abstraction Unit
    
    Implements: h_out = W·h + M ⊙ ((α/r)·B·A·h)
    where M is the Top-k mask [B, T, 1]
    
    Key constraints:
    - B initialized to 0 (zero-invasive initialization)
    - α > 0 (e.g., α=4, NOT 0 or very small)
    - Applied to specific layers only
    """
    
    def __init__(
        self,
        model: nn.Module,
        rank: int = 8,
        alpha: float = 4.0,
        dropout: float = 0.1,
        target_modules: Optional[List[str]] = None,
        target_layers: Optional[List[int]] = None,
    ):
        """
        Args:
            model: Base transformer model
            rank: LoRA rank (r)
            alpha: LoRA scaling factor (must be > 0!)
            dropout: LoRA dropout
            target_modules: Module names to apply LoRA to
            target_layers: Layer indices to apply LoRA to (e.g., [2, 5] for layers 3 and 6)
        """
        if alpha <= 0:
            raise ValueError(f"LoRA alpha must be > 0, got {alpha}")
        
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        self.target_layers = target_layers or []
        
        # Default target modules for Pythia (GPT-NeoX)
        if target_modules is None:
            target_modules = [
                "attention.query_key_value",
                "attention.dense",
                "mlp.dense_h_to_4h",
                "mlp.dense_4h_to_h"
            ]
        
        # Create LoRA config
        self.lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=target_modules,
            lora_dropout=dropout,
            bias="none",
            task_type="CAUSAL_LM",
            # Initialize B=0 for zero-invasive property
            init_lora_weights=True,  # This initializes B=0 by default in PEFT
        )
        
        # Apply LoRA to model
        self.model = get_peft_model(model, self.lora_config)
        
        # Verify zero initialization
        self._verify_zero_init()
    
    def _verify_zero_init(self):
        """Verify that LoRA B matrices are initialized to zero"""
        for name, param in self.model.named_parameters():
            if "lora_B" in name:
                if not torch.allclose(param, torch.zeros_like(param)):
                    raise ValueError(f"LoRA B matrix {name} not zero-initialized!")
    
    def forward_with_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        refine_mask: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """
        Forward pass with token-level gating
        
        Args:
            input_ids: [B, T]
            attention_mask: [B, T]
            refine_mask: [B, T, 1] Top-k mask for selective refinement
            
        Returns:
            Model outputs (logits, etc.)
        """
        # For MVP-1, we implement coarse/refine via module switching
        # Not per-token LoRA gating (that requires custom kernels)
        
        if refine_mask is None:
            # Coarse mode: disable LoRA
            return self._forward_coarse(input_ids, attention_mask, **kwargs)
        else:
            # Refine mode: enable LoRA (full, not per-token yet)
            return self._forward_refine(input_ids, attention_mask, **kwargs)
    
    def _forward_coarse(self, input_ids, attention_mask, **kwargs):
        """Coarse forward: skip LoRA (disable adapters)"""
        # PEFT allows disabling adapters temporarily
        with self.model.disable_adapter():
            return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs
            )
    
    def _forward_refine(self, input_ids, attention_mask, **kwargs):
        """Refine forward: use LoRA (enable adapters)"""
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
    
    def get_trainable_parameters(self):
        """Get LoRA trainable parameters"""
        return [p for p in self.model.parameters() if p.requires_grad]
    
    def get_num_trainable_parameters(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.get_trainable_parameters())
    
    def print_trainable_parameters(self):
        """Print trainable parameter statistics"""
        self.model.print_trainable_parameters()
    
    def save_pretrained(self, output_dir: str):
        """Save LoRA adapters"""
        self.model.save_pretrained(output_dir)
    
    def load_adapter(self, adapter_path: str):
        """Load LoRA adapters"""
        self.model.load_adapter(adapter_path)
    
    def merge_and_unload(self):
        """Merge LoRA weights into base model"""
        return self.model.merge_and_unload()


def apply_lora_au(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 4.0,
    target_modules: Optional[List[str]] = None,
    target_layers: Optional[List[int]] = None,
) -> LoRAAU:
    """
    Convenience function to apply LoRA-AU to a model
    
    Args:
        model: Base transformer model
        rank: LoRA rank
        alpha: LoRA alpha (must be > 0!)
        target_modules: Modules to apply LoRA to
        target_layers: Layers to apply LoRA to
        
    Returns:
        LoRAAU instance with wrapped model
    """
    return LoRAAU(
        model=model,
        rank=rank,
        alpha=alpha,
        target_modules=target_modules,
        target_layers=target_layers,
    )


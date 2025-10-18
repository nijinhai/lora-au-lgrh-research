"""Layer-Gated Residual Highway (L-GRH) implementation"""

import torch
import torch.nn as nn
from typing import Literal, Optional


class LGRH(nn.Module):
    """
    Layer-Gated Residual Highway
    
    Formula: y = x + γ·H(x)
    
    Key constraints:
    - γ initialized to 0 (zero-invasive, identity gradient path)
    - H(x) can be widened MLP or extra attention heads
    """
    
    def __init__(
        self,
        d_model: int,
        highway_type: Literal["mlp", "attention"] = "mlp",
        mlp_expansion: float = 1.5,
        n_heads: int = 2,
        dropout: float = 0.1,
        gamma_init: float = 0.0,
    ):
        """
        Args:
            d_model: Hidden dimension
            highway_type: Type of highway module ('mlp' or 'attention')
            mlp_expansion: MLP expansion factor (e.g., 1.5x)
            n_heads: Number of attention heads (if highway_type='attention')
            dropout: Dropout rate
            gamma_init: Initial value of γ (must be 0 for zero-invasive)
        """
        super().__init__()
        
        if gamma_init != 0.0:
            raise ValueError(f"gamma_init must be 0.0 for zero-invasive property, got {gamma_init}")
        
        self.d_model = d_model
        self.highway_type = highway_type
        
        # Gate parameter γ (scalar, initialized to 0)
        self.gamma = nn.Parameter(torch.tensor(gamma_init))
        
        # Highway module H(x)
        if highway_type == "mlp":
            self.highway = self._build_mlp_highway(d_model, mlp_expansion, dropout)
        elif highway_type == "attention":
            self.highway = self._build_attention_highway(d_model, n_heads, dropout)
        else:
            raise ValueError(f"Unknown highway_type: {highway_type}")
    
    def _build_mlp_highway(self, d_model: int, expansion: float, dropout: float) -> nn.Module:
        """Build widened MLP highway: d → expansion*d → d"""
        d_intermediate = int(d_model * expansion)
        return nn.Sequential(
            nn.Linear(d_model, d_intermediate),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_intermediate, d_model),
            nn.Dropout(dropout),
        )
    
    def _build_attention_highway(self, d_model: int, n_heads: int, dropout: float) -> nn.Module:
        """Build extra attention heads as highway"""
        # Simplified: just use MultiheadAttention
        return nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass: y = x + γ·H(x)
        
        Args:
            x: [B, T, d_model]
            mask: [B, T, 1] Token-level gating mask (Top-k mask)
            attention_mask: [B, T] Attention mask (for padding)
            
        Returns:
            y: [B, T, d_model]
        """
        # Compute H(x)
        if self.highway_type == "mlp":
            h_x = self.highway(x)
        else:  # attention
            # MultiheadAttention expects (query, key, value)
            # For self-attention: all are x
            h_x, _ = self.highway(x, x, x, key_padding_mask=attention_mask)
        
        # Apply gating: y = x + γ·H(x)
        if mask is None:
            # No token-level gating, apply uniformly
            y = x + self.gamma * h_x
        else:
            # Token-level gating: only apply to masked positions
            # mask shape: [B, T, 1], broadcasts across d_model
            y = x + mask * (self.gamma * h_x)
        
        return y
    
    def get_gamma_value(self) -> float:
        """Get current gamma value"""
        return self.gamma.item()
    
    def verify_zero_init(self) -> bool:
        """Verify γ is initialized to 0"""
        return torch.allclose(self.gamma, torch.tensor(0.0))


class LGRHWrapper:
    """
    Wrapper to inject L-GRH into specific layers of a transformer
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layers: list,
        d_model: int,
        highway_type: str = "mlp",
        mlp_expansion: float = 1.5,
        gamma_init: float = 0.0,
    ):
        """
        Args:
            model: Base transformer model
            target_layers: List of layer indices to inject L-GRH (e.g., [2, 5])
            d_model: Hidden dimension
            highway_type: 'mlp' or 'attention'
            mlp_expansion: MLP expansion factor
            gamma_init: Initial γ value (must be 0.0)
        """
        self.model = model
        self.target_layers = target_layers
        self.lgrh_modules = nn.ModuleDict()
        
        # Create L-GRH module for each target layer
        for layer_idx in target_layers:
            self.lgrh_modules[f"layer_{layer_idx}"] = LGRH(
                d_model=d_model,
                highway_type=highway_type,
                mlp_expansion=mlp_expansion,
                gamma_init=gamma_init,
            )
        
        # Verify zero initialization
        self._verify_zero_init()
    
    def _verify_zero_init(self):
        """Verify all γ parameters are 0"""
        for name, module in self.lgrh_modules.items():
            if not module.verify_zero_init():
                raise ValueError(f"L-GRH {name} not zero-initialized!")
    
    def apply_lgrh(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply L-GRH if this layer is a target layer
        
        Args:
            hidden_states: [B, T, d_model]
            layer_idx: Current layer index
            mask: [B, T, 1] Top-k mask
            attention_mask: [B, T] Padding mask
            
        Returns:
            Modified hidden_states
        """
        if layer_idx in self.target_layers:
            lgrh = self.lgrh_modules[f"layer_{layer_idx}"]
            return lgrh(hidden_states, mask, attention_mask)
        else:
            return hidden_states
    
    def get_gamma_values(self) -> dict:
        """Get all gamma values"""
        return {
            name: module.get_gamma_value()
            for name, module in self.lgrh_modules.items()
        }
    
    def get_trainable_parameters(self):
        """Get L-GRH trainable parameters"""
        return [p for p in self.lgrh_modules.parameters() if p.requires_grad]


def apply_lgrh(
    model: nn.Module,
    target_layers: list,
    d_model: int,
    highway_type: str = "mlp",
    mlp_expansion: float = 1.5,
) -> LGRHWrapper:
    """
    Convenience function to apply L-GRH to a model
    
    Args:
        model: Base transformer model
        target_layers: Layer indices (e.g., [2, 5] for layers 3 and 6)
        d_model: Hidden dimension
        highway_type: 'mlp' or 'attention'
        mlp_expansion: MLP expansion factor
        
    Returns:
        LGRHWrapper instance
    """
    return LGRHWrapper(
        model=model,
        target_layers=target_layers,
        d_model=d_model,
        highway_type=highway_type,
        mlp_expansion=mlp_expansion,
        gamma_init=0.0,  # Always 0 for zero-invasive
    )


"""
Step 2 Training Monitor

Tracks and logs AU/L-GRH specific metrics during training:
- LoRA weight norms (ΔW)
- L-GRH gamma values (γ)
- Parameter update rates
- Gradient statistics
"""

import torch
import os
from pathlib import Path
from typing import Optional, Dict, Any
import json


class Step2Monitor:
    """Monitor for Step 2 training (AU + L-GRH)"""
    
    def __init__(
        self,
        lora_model,
        lgrh_wrapper,
        output_dir: str,
        log_interval: int = 10,
    ):
        """
        Args:
            lora_model: LoRA-AU model instance
            lgrh_wrapper: L-GRH wrapper instance
            output_dir: Directory to save logs
            log_interval: Steps between logging
        """
        self.lora_model = lora_model
        self.lgrh_wrapper = lgrh_wrapper
        self.output_dir = Path(output_dir)
        self.log_interval = log_interval
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize tracking
        self.step = 0
        self.history = {
            "steps": [],
            "lora_B_norms": {},
            "lora_grad_norms": {},
            "gamma_values": {},
            "gamma_grads": {},
        }
        
        # Identify LoRA B matrices
        self.lora_B_params = {}
        for name, param in lora_model.model.named_parameters():
            if "lora_B" in name and param.requires_grad:
                # Shorten name for readability
                short_name = self._shorten_param_name(name)
                self.lora_B_params[short_name] = param
        
        print(f"\nStep2Monitor initialized:")
        print(f"  Tracking {len(self.lora_B_params)} LoRA B matrices")
        if lgrh_wrapper:
            print(f"  Tracking {len(lgrh_wrapper.lgrh_modules)} L-GRH γ parameters")
        print(f"  Log interval: every {log_interval} steps")
        print(f"  Output: {self.output_dir}\n")
    
    def _shorten_param_name(self, name: str) -> str:
        """Shorten parameter name for readability"""
        # Example: "base_model.model.gpt_neox.layers.2.attention.query_key_value.lora_B.default"
        # -> "layer2.attn.qkv.B"
        parts = name.split(".")
        
        # Extract layer number
        layer_idx = None
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts):
                layer_idx = parts[i + 1]
                break
        
        # Extract module type
        if "query_key_value" in name:
            module = "qkv"
        elif "attention.dense" in name:
            module = "attn_out"
        elif "dense_h_to_4h" in name:
            module = "mlp_up"
        elif "dense_4h_to_h" in name:
            module = "mlp_down"
        else:
            module = "unknown"
        
        if layer_idx:
            return f"layer{layer_idx}.{module}"
        else:
            return name.split(".")[-2]  # Fallback
    
    def log_step(self, step: int):
        """Log metrics at current step"""
        self.step = step
        
        if step % self.log_interval != 0:
            return
        
        self.history["steps"].append(step)
        
        # Track LoRA B norms
        for name, param in self.lora_B_params.items():
            norm = torch.norm(param).item()
            
            if name not in self.history["lora_B_norms"]:
                self.history["lora_B_norms"][name] = []
            self.history["lora_B_norms"][name].append(norm)
            
            # Track gradients if available
            if param.grad is not None:
                grad_norm = torch.norm(param.grad).item()
                if name not in self.history["lora_grad_norms"]:
                    self.history["lora_grad_norms"][name] = []
                self.history["lora_grad_norms"][name].append(grad_norm)
        
        # Track L-GRH gamma values
        if self.lgrh_wrapper:
            for module_name, module in self.lgrh_wrapper.lgrh_modules.items():
                gamma = module.gamma.item()
                
                if module_name not in self.history["gamma_values"]:
                    self.history["gamma_values"][module_name] = []
                self.history["gamma_values"][module_name].append(gamma)
                
                # Track gradient if available
                if module.gamma.grad is not None:
                    gamma_grad = module.gamma.grad.item()
                    if module_name not in self.history["gamma_grads"]:
                        self.history["gamma_grads"][module_name] = []
                    self.history["gamma_grads"][module_name].append(gamma_grad)
    
    def print_current_stats(self):
        """Print current statistics"""
        if not self.history["steps"]:
            return
        
        print(f"\n[Step {self.step}] AU/L-GRH Stats:")
        
        # LoRA B norms
        print("  LoRA B norms:")
        for name in sorted(self.lora_B_params.keys())[:3]:  # Print first 3
            if name in self.history["lora_B_norms"] and self.history["lora_B_norms"][name]:
                current_norm = self.history["lora_B_norms"][name][-1]
                print(f"    {name}: {current_norm:.4e}")
        
        if len(self.lora_B_params) > 3:
            print(f"    ... and {len(self.lora_B_params) - 3} more")
        
        # L-GRH gamma values
        if self.lgrh_wrapper:
            print("  L-GRH γ values:")
            for module_name in sorted(self.history["gamma_values"].keys()):
                if self.history["gamma_values"][module_name]:
                    current_gamma = self.history["gamma_values"][module_name][-1]
                    print(f"    {module_name}: {current_gamma:.6f}")
    
    def save_history(self, filename: str = "step2_metrics.json"):
        """Save tracking history to JSON"""
        output_path = self.output_dir / filename
        
        with open(output_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"\nStep 2 metrics saved to: {output_path}")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics"""
        if not self.history["steps"]:
            return {}
        
        summary = {
            "total_steps": len(self.history["steps"]),
            "lora_B_norms": {},
            "gamma_values": {},
        }
        
        # LoRA B norm changes
        for name, norms in self.history["lora_B_norms"].items():
            if norms:
                summary["lora_B_norms"][name] = {
                    "initial": norms[0],
                    "final": norms[-1],
                    "max": max(norms),
                    "change": norms[-1] - norms[0],
                }
        
        # Gamma value changes
        for name, gammas in self.history["gamma_values"].items():
            if gammas:
                summary["gamma_values"][name] = {
                    "initial": gammas[0],
                    "final": gammas[-1],
                    "max": max(gammas),
                    "min": min(gammas),
                    "change": gammas[-1] - gammas[0],
                }
        
        return summary
    
    def print_summary(self):
        """Print summary statistics"""
        summary = self.get_summary()
        
        if not summary:
            print("\nNo tracking data available.")
            return
        
        print("\n" + "="*60)
        print("STEP 2 TRAINING SUMMARY")
        print("="*60)
        print(f"Total logged steps: {summary['total_steps']}")
        
        print("\nLoRA B Matrix Changes:")
        for name in sorted(summary["lora_B_norms"].keys())[:5]:  # Top 5
            stats = summary["lora_B_norms"][name]
            print(f"  {name}:")
            print(f"    Initial: {stats['initial']:.4e}")
            print(f"    Final:   {stats['final']:.4e}")
            print(f"    Change:  {stats['change']:.4e} ({stats['change']/max(stats['initial'], 1e-10)*100:+.1f}%)")
        
        if len(summary["lora_B_norms"]) > 5:
            print(f"  ... and {len(summary['lora_B_norms']) - 5} more")
        
        if summary["gamma_values"]:
            print("\nL-GRH γ Parameter Changes:")
            for name in sorted(summary["gamma_values"].keys()):
                stats = summary["gamma_values"][name]
                print(f"  {name}:")
                print(f"    Initial: {stats['initial']:.6f}")
                print(f"    Final:   {stats['final']:.6f}")
                print(f"    Change:  {stats['change']:+.6f}")
                print(f"    Range:   [{stats['min']:.6f}, {stats['max']:.6f}]")
        
        print("="*60 + "\n")


def create_step2_monitor(
    lora_model,
    lgrh_wrapper,
    output_dir: str,
    log_interval: int = 10,
) -> Step2Monitor:
    """
    Convenience function to create Step2Monitor
    
    Args:
        lora_model: LoRA-AU model
        lgrh_wrapper: L-GRH wrapper (can be None)
        output_dir: Output directory
        log_interval: Steps between logging
        
    Returns:
        Step2Monitor instance
    """
    return Step2Monitor(
        lora_model=lora_model,
        lgrh_wrapper=lgrh_wrapper,
        output_dir=output_dir,
        log_interval=log_interval,
    )


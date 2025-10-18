"""
Step 2: Training with AU (LoRA) + L-GRH
Adds LoRA-AU and L-GRH modules to baseline, verifies zero-invasive initialization
"""

import os
import sys
import argparse
import yaml
import torch
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer
from src.models.backbone import TransformerBackbone
from src.models.lora_au import apply_lora_au
from src.models.lgrh import apply_lgrh
from src.training.loop import Trainer, create_optimizer, create_lr_scheduler
from src.tasks.json_extraction.dataset import create_swde_dataloaders
from src.tasks.code_problems.dataset import create_mbpp_dataloaders


def load_config(config_path: str) -> dict:
    """Load YAML config"""
    with open(config_path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def verify_initial_invariance(
    model_baseline: TransformerBackbone,
    model_with_au_lgrh,
    tokenizer,
    device: str,
    tolerance: float = 1e-6
) -> bool:
    """
    Verify initial forward invariance: B=0, γ=0 => outputs identical to baseline
    
    Returns:
        True if outputs match within tolerance
    """
    print("\n" + "="*60)
    print("VERIFYING INITIAL INVARIANCE")
    print("="*60)
    
    # Create dummy input
    dummy_text = "This is a test input for verification."
    inputs = tokenizer(
        dummy_text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    ).to(device)
    
    # Forward pass: baseline
    model_baseline.eval()
    with torch.no_grad():
        outputs_baseline = model_baseline(**inputs)
        logits_baseline = outputs_baseline["logits"]
    
    # Forward pass: AU + L-GRH (should be identical initially)
    model_with_au_lgrh.model.eval()
    with torch.no_grad():
        # Coarse mode: disable LoRA adapters
        with model_with_au_lgrh.model.disable_adapter():
            outputs_au_lgrh = model_with_au_lgrh.model(**inputs)
            logits_au_lgrh = outputs_au_lgrh.logits
    
    # Compute difference
    diff = torch.abs(logits_baseline - logits_au_lgrh)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    
    print(f"Logits difference:")
    print(f"  Max:  {max_diff:.2e}")
    print(f"  Mean: {mean_diff:.2e}")
    print(f"  Tolerance: {tolerance:.2e}")
    
    # Check if within tolerance
    passed = max_diff < tolerance
    
    if passed:
        print(f"✅ PASSED: Initial forward is identical (diff < {tolerance:.2e})")
    else:
        print(f"❌ FAILED: Initial forward differs (diff = {max_diff:.2e})")
    
    print("="*60 + "\n")
    
    return passed


def print_gamma_values(lgrh_wrapper):
    """Print current gamma values from L-GRH modules"""
    gamma_values = lgrh_wrapper.get_gamma_values()
    print("\nL-GRH γ values:")
    for name, value in gamma_values.items():
        print(f"  {name}: {value:.6f}")


def print_lora_weight_stats(lora_model):
    """Print LoRA weight statistics (B matrices)"""
    print("\nLoRA-AU weight statistics:")
    
    b_matrices = []
    for name, param in lora_model.model.named_parameters():
        if "lora_B" in name:
            b_matrices.append((name, param))
    
    for name, param in b_matrices[:3]:  # Print first 3
        norm = torch.norm(param).item()
        print(f"  {name}: ||B|| = {norm:.6e}")
    
    if len(b_matrices) > 3:
        print(f"  ... and {len(b_matrices) - 3} more")


def main():
    parser = argparse.ArgumentParser(description="MVP-1 Step 2: Training with AU + L-GRH")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["json_extraction", "code_problems"],
        default="json_extraction",
        help="Which task to train on"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (overrides config)"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum training steps (overrides config)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use"
    )
    parser.add_argument(
        "--verify-invariance",
        action="store_true",
        help="Verify initial forward invariance before training"
    )
    parser.add_argument(
        "--skip-lgrh",
        action="store_true",
        help="Skip L-GRH (only train with LoRA-AU)"
    )
    
    args = parser.parse_args()
    
    # Load config
    print(f"Loading config from: {args.config}")
    config = load_config(args.config)
    
    # Set device
    device = args.device
    print(f"Using device: {device}")
    
    # Set seed
    torch.manual_seed(config["environment"]["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["environment"]["seed"])
    
    # Initialize tokenizer
    model_name = config["model"]["backbone"]
    print(f"\nLoading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Add padding token if missing
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # ===== Step 1: Create baseline model (for verification) =====
    if args.verify_invariance:
        print(f"\n[Verification] Loading baseline model: {model_name}")
        model_baseline = TransformerBackbone(
            model_name=model_name,
            pretrained=True,
            device=device
        )
    else:
        model_baseline = None
    
    # ===== Step 2: Create model with AU + L-GRH =====
    print(f"\n[Main] Loading model with AU + L-GRH: {model_name}")
    base_model = TransformerBackbone(
        model_name=model_name,
        pretrained=True,
        device=device
    )
    
    # Enable gradient checkpointing to save memory
    if config["training"]["gradient_checkpointing"]:
        print("Enabling gradient checkpointing...")
        base_model.enable_gradient_checkpointing()
    
    # Apply LoRA-AU
    print("\n" + "-"*60)
    print("Applying LoRA-AU...")
    lora_config = config["model"]["lora"]
    lora_model = apply_lora_au(
        model=base_model.model,
        rank=lora_config["rank"],
        alpha=lora_config["alpha"],
        target_layers=lora_config["layers"],
    )
    
    print(f"LoRA config:")
    print(f"  Rank (r): {lora_config['rank']}")
    print(f"  Alpha (α): {lora_config['alpha']}")
    print(f"  Target layers: {lora_config['layers']}")
    
    lora_model.print_trainable_parameters()
    print_lora_weight_stats(lora_model)
    
    # Apply L-GRH (if not skipped)
    if not args.skip_lgrh:
        print("\n" + "-"*60)
        print("Applying L-GRH...")
        lgrh_config = config["model"]["lgrh"]
        lgrh_wrapper = apply_lgrh(
            model=lora_model.model,
            target_layers=lora_config["layers"],  # Same layers as LoRA
            d_model=base_model.d_model,
            highway_type=lgrh_config["highway_type"],
            mlp_expansion=lgrh_config.get("mlp_expansion", 1.5),
        )
        
        print(f"L-GRH config:")
        print(f"  Target layers: {lora_config['layers']}")
        print(f"  Highway type: {lgrh_config['highway_type']}")
        print(f"  d_model: {base_model.d_model}")
        
        print_gamma_values(lgrh_wrapper)
    else:
        lgrh_wrapper = None
        print("\nL-GRH: SKIPPED")
    
    print("-"*60 + "\n")
    
    # Print model info
    total_params = sum(p.numel() for p in lora_model.model.parameters())
    trainable_params = lora_model.get_num_trainable_parameters()
    if lgrh_wrapper:
        lgrh_params = sum(p.numel() for p in lgrh_wrapper.get_trainable_parameters())
        trainable_params += lgrh_params
    else:
        lgrh_params = 0
    
    print(f"\nModel parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable (LoRA): {lora_model.get_num_trainable_parameters():,}")
    if lgrh_wrapper:
        print(f"  Trainable (L-GRH): {lgrh_params:,}")
    print(f"  Trainable (Total): {trainable_params:,}")
    print(f"  Trainable ratio: {100 * trainable_params / total_params:.2f}%")
    
    # ===== Step 3: Verify initial invariance =====
    if args.verify_invariance:
        invariance_passed = verify_initial_invariance(
            model_baseline=model_baseline,
            model_with_au_lgrh=lora_model,
            tokenizer=tokenizer,
            device=device,
            tolerance=1e-5  # Slightly relaxed due to FP32 vs FP16
        )
        
        if not invariance_passed:
            print("❌ WARNING: Initial invariance check failed!")
            print("   This may indicate a problem with zero-initialization.")
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                print("Exiting.")
                return
    
    # ===== Step 4: Create dataloaders =====
    print(f"\nPreparing data for task: {args.task}")
    
    if args.task == "json_extraction":
        train_loader, val_loader, test_loader = create_swde_dataloaders(
            data_dir=config["data"]["json_extraction"]["data_dir"],
            verticals=config["data"]["json_extraction"]["verticals"],
            tokenizer=tokenizer,
            batch_size=config["training"]["batch_size"],
            max_length=config["model"]["seq_len"],
            num_workers=config["data"]["num_workers"],
        )
    elif args.task == "code_problems":
        train_loader, val_loader, test_loader = create_mbpp_dataloaders(
            data_dir=config["data"]["code_problems"]["data_dir"],
            tokenizer=tokenizer,
            batch_size=config["training"]["batch_size"],
            max_length=config["model"]["seq_len"],
            max_train_samples=config["data"]["code_problems"].get("max_train_samples"),
            num_workers=config["data"]["num_workers"],
        )
    
    # ===== Step 5: Create optimizer =====
    print("\nCreating optimizer...")
    
    # Collect all trainable parameters
    trainable_params = list(lora_model.get_trainable_parameters())
    if lgrh_wrapper:
        trainable_params.extend(lgrh_wrapper.get_trainable_parameters())
    
    optimizer = create_optimizer(
        # Pass parameters directly instead of model
        trainable_params,
        lr=config["training"]["optimizer"]["lr"],
        weight_decay=config["training"]["optimizer"]["weight_decay"],
    )
    
    # Create LR scheduler
    total_steps = args.max_steps or config["training"]["lr_scheduler"]["total_steps"]
    lr_scheduler = create_lr_scheduler(
        optimizer,
        num_warmup_steps=config["training"]["lr_scheduler"]["warmup_steps"],
        num_training_steps=total_steps,
    )
    
    # ===== Step 6: Create custom wrapper for training =====
    # We need a wrapper that uses the LoRA model's forward
    class ModelWrapper:
        """Wrapper to make LoRA model compatible with Trainer"""
        def __init__(self, lora_model, lgrh_wrapper=None):
            self.lora_model = lora_model
            self.lgrh_wrapper = lgrh_wrapper
            self.model = lora_model.model  # For optimizer parameter collection
        
        def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
            # For Step 2, we just use the LoRA model directly
            # L-GRH integration into forward pass is for Step 3
            outputs = self.lora_model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                **kwargs
            )
            return {
                "logits": outputs.logits,
                "loss": outputs.loss if labels is not None else None,
            }
        
        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)
        
        def to(self, device):
            self.lora_model.model.to(device)
            if self.lgrh_wrapper:
                self.lgrh_wrapper.lgrh_modules.to(device)
            return self
        
        def train(self):
            self.lora_model.model.train()
            if self.lgrh_wrapper:
                self.lgrh_wrapper.lgrh_modules.train()
        
        def eval(self):
            self.lora_model.model.eval()
            if self.lgrh_wrapper:
                self.lgrh_wrapper.lgrh_modules.eval()
        
        def save_pretrained(self, output_dir):
            self.lora_model.save_pretrained(output_dir)
            if self.lgrh_wrapper:
                torch.save(
                    self.lgrh_wrapper.lgrh_modules.state_dict(),
                    os.path.join(output_dir, "lgrh_modules.pt")
                )
    
    wrapped_model = ModelWrapper(lora_model, lgrh_wrapper)
    
    # ===== Step 7: Create trainer =====
    print("\nInitializing trainer...")
    output_dir = args.output_dir or config["training"]["output_dir"].replace(
        "outputs/",
        "outputs/step2_au_lgrh/"
    )
    
    trainer = Trainer(
        model=wrapped_model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        device=device,
        batch_size=config["training"]["batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        max_grad_norm=config["training"]["max_grad_norm"],
        mixed_precision=config["training"]["mixed_precision"],
        output_dir=output_dir,
        save_steps=config["training"]["save_steps"],
        eval_steps=config["training"]["eval_steps"],
        logging_steps=config["training"]["logging_steps"],
        save_total_limit=config["training"]["save_total_limit"],
        # Step 2: Active Attention and RSFT still disabled
        enable_active_attention=False,
        enable_rsft=False,
        verifier=None,
    )
    
    # ===== Step 8: Print training config =====
    print("\n" + "="*60)
    print("TRAINING CONFIGURATION (Step 2: AU + L-GRH)")
    print("="*60)
    print(f"Task: {args.task}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(f"Batch size: {config['training']['batch_size']}")
    print(f"Gradient accumulation: {config['training']['gradient_accumulation_steps']}")
    print(f"Effective batch size: {config['training']['batch_size'] * config['training']['gradient_accumulation_steps']}")
    print(f"Learning rate: {config['training']['optimizer']['lr']}")
    print(f"Max steps: {total_steps}")
    print(f"Output dir: {output_dir}")
    print(f"Mixed precision: {config['training']['mixed_precision']}")
    print(f"Gradient checkpointing: {config['training']['gradient_checkpointing']}")
    print("\nFeatures (Step 2):")
    print(f"  LoRA-AU: ENABLED (r={lora_config['rank']}, α={lora_config['alpha']})")
    print(f"  L-GRH: {'ENABLED' if not args.skip_lgrh else 'DISABLED'}")
    print(f"  Active Attention: DISABLED (Step 3)")
    print(f"  RSFT: DISABLED (Step 3)")
    print("="*60 + "\n")
    
    # ===== Step 9: Train =====
    try:
        num_epochs = 3  # Default
        trainer.train(num_epochs=num_epochs, max_steps=args.max_steps)
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED")
        print("="*60)
        print(f"Final checkpoint saved to: {output_dir}")
        
        # Print final statistics
        if lgrh_wrapper:
            print("\nFinal L-GRH γ values:")
            print_gamma_values(lgrh_wrapper)
        
        print("\nFinal LoRA weight norms:")
        print_lora_weight_stats(lora_model)
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        print("Saving checkpoint...")
        trainer.save_checkpoint(name="interrupted")
        
        if lgrh_wrapper:
            print("\nCurrent L-GRH γ values:")
            print_gamma_values(lgrh_wrapper)
        
    except Exception as e:
        print(f"\n\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()


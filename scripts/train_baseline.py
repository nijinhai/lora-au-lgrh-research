"""
Step 1: Baseline training script
Pure Transformer, no AU/L-GRH, no Active Attention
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
from src.training.loop import Trainer, create_optimizer, create_lr_scheduler
from src.tasks.json_extraction.dataset import create_swde_dataloaders
from src.tasks.code_problems.dataset import create_mbpp_dataloaders


def load_config(config_path: str) -> dict:
    """Load YAML config"""
    with open(config_path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="MVP-1 Step 1: Baseline Training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["json_extraction", "code_problems", "both"],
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
    
    # Initialize model
    print(f"\nLoading model: {model_name}")
    model = TransformerBackbone(
        model_name=model_name,
        pretrained=True,
        device=device
    )
    
    # Enable gradient checkpointing to save memory
    if config["training"]["gradient_checkpointing"]:
        print("Enabling gradient checkpointing...")
        model.enable_gradient_checkpointing()
    
    # Print model info
    total_params = model.get_num_parameters()
    trainable_params = model.get_num_parameters(only_trainable=True)
    print(f"\nModel parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    # Create dataloaders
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
    else:  # both
        # For MVP-1, train on one task at a time
        print("Training on both tasks not implemented yet. Use --task to select one.")
        return
    
    # Create optimizer
    print("\nCreating optimizer...")
    optimizer = create_optimizer(
        model.model,  # Get the underlying model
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
    
    # Create trainer
    print("\nInitializing trainer...")
    output_dir = args.output_dir or config["training"]["output_dir"]
    
    trainer = Trainer(
        model=model,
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
        # Step 1: Baseline - all features disabled
        enable_active_attention=False,
        enable_rsft=False,
        verifier=None,
    )
    
    # Print training config
    print("\n" + "="*60)
    print("TRAINING CONFIGURATION (Step 1: Baseline)")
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
    print("\nFeatures (Step 1):")
    print(f"  LoRA-AU: DISABLED")
    print(f"  L-GRH: DISABLED")
    print(f"  Active Attention: DISABLED")
    print(f"  RSFT: DISABLED")
    print("="*60 + "\n")
    
    # Train
    try:
        num_epochs = 3  # Default
        trainer.train(num_epochs=num_epochs, max_steps=args.max_steps)
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED")
        print("="*60)
        print(f"Final checkpoint saved to: {output_dir}")
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        print("Saving checkpoint...")
        trainer.save_checkpoint(name="interrupted")
    except Exception as e:
        print(f"\n\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()


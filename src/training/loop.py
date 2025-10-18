"""Training loop for MVP-1"""

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
from typing import Dict, Any, Optional
from pathlib import Path
import json
from tqdm import tqdm


class Trainer:
    """
    MVP-1 Trainer
    
    Supports:
    - Step 1: Baseline (pure Transformer)
    - Step 2: AU + L-GRH
    - Step 3: Active Attention + RSFT
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[Any] = None,
        device: str = "cuda",
        # Training config
        batch_size: int = 1,
        gradient_accumulation_steps: int = 32,
        max_grad_norm: float = 1.0,
        mixed_precision: str = "fp16",
        # Checkpointing
        output_dir: str = "./outputs",
        save_steps: int = 1000,
        eval_steps: int = 500,
        logging_steps: int = 50,
        save_total_limit: int = 3,
        # Features
        enable_active_attention: bool = False,
        enable_rsft: bool = False,
        verifier: Optional[Any] = None,
    ):
        """Initialize trainer"""
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device
        
        # Training config
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.mixed_precision = mixed_precision
        
        # Checkpointing
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_steps = save_steps
        self.eval_steps = eval_steps
        self.logging_steps = logging_steps
        self.save_total_limit = save_total_limit
        
        # Features
        self.enable_active_attention = enable_active_attention
        self.enable_rsft = enable_rsft
        self.verifier = verifier
        
        # Optimizer (default: AdamW)
        if optimizer is None:
            self.optimizer = AdamW(
                model.parameters(),
                lr=3e-4,
                betas=(0.9, 0.999),
                weight_decay=0.01,
                eps=1e-8,
            )
        else:
            self.optimizer = optimizer
        
        # LR scheduler
        self.lr_scheduler = lr_scheduler
        
        # Mixed precision
        self.scaler = GradScaler() if mixed_precision == "fp16" else None
        
        # Tracking
        self.global_step = 0
        self.epoch = 0
        self.training_stats = []
        self.checkpoints = []
    
    def train(self, num_epochs: int = 3, max_steps: Optional[int] = None):
        """
        Main training loop
        
        Args:
            num_epochs: Number of epochs
            max_steps: Maximum steps (overrides epochs if set)
        """
        self.model.train()
        
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Total steps per epoch: {len(self.train_dataloader)}")
        print(f"Gradient accumulation steps: {self.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.batch_size * self.gradient_accumulation_steps}")
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            print(f"\n=== Epoch {epoch + 1}/{num_epochs} ===")
            
            epoch_loss = 0.0
            epoch_steps = 0
            
            progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch + 1}")
            
            for step, batch in enumerate(progress_bar):
                # Training step
                loss, metrics = self.training_step(batch)
                
                if loss is not None:
                    epoch_loss += loss
                    epoch_steps += 1
                
                # Logging
                if self.global_step % self.logging_steps == 0:
                    avg_loss = epoch_loss / max(epoch_steps, 1)
                    progress_bar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "step": self.global_step,
                    })
                    
                    # Record stats
                    self.training_stats.append({
                        "step": self.global_step,
                        "epoch": epoch,
                        "loss": avg_loss,
                        **metrics,
                    })
                
                # Evaluation
                if self.val_dataloader is not None and self.global_step % self.eval_steps == 0:
                    self.evaluate()
                    self.model.train()
                
                # Save checkpoint
                if self.global_step % self.save_steps == 0 and self.global_step > 0:
                    self.save_checkpoint()
                
                # Check max steps
                if max_steps is not None and self.global_step >= max_steps:
                    print(f"\nReached max_steps={max_steps}, stopping training.")
                    return
            
            # End of epoch
            avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
            print(f"Epoch {epoch + 1} finished. Average loss: {avg_epoch_loss:.4f}")
        
        print("\n=== Training completed ===")
        self.save_checkpoint(name="final")
        self.save_training_stats()
    
    def training_step(self, batch: Dict[str, torch.Tensor]) -> tuple:
        """
        Single training step
        
        Args:
            batch: Dictionary with input_ids, attention_mask, labels
            
        Returns:
            (loss, metrics)
        """
        # Move to device
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        labels = batch["labels"].to(self.device)
        
        # Forward pass
        with autocast(enabled=(self.mixed_precision == "fp16")):
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            
            loss = outputs.get("loss", None)
            if loss is None:
                # Compute loss manually
                logits = outputs["logits"]
                loss = nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100,
                )
        
        # RSFT: verify output
        if self.enable_rsft and self.verifier is not None:
            # For MVP-1 baseline: skip RSFT logic
            # Will implement in Step 3
            pass
        
        # Backward pass
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Gradient accumulation
        if (self.global_step + 1) % self.gradient_accumulation_steps == 0:
            # Gradient clipping
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            # Optimizer step
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            # LR scheduler step
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            
            # Zero gradients
            self.optimizer.zero_grad()
        
        self.global_step += 1
        
        # Metrics
        metrics = {
            "lr": self.optimizer.param_groups[0]["lr"],
        }
        
        return loss.item(), metrics
    
    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set"""
        if self.val_dataloader is None:
            return {}
        
        print("\n--- Evaluating ---")
        self.model.eval()
        
        total_loss = 0.0
        total_steps = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Eval"):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                labels = batch["labels"].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                
                loss = outputs.get("loss")
                if loss is not None:
                    total_loss += loss.item()
                    total_steps += 1
        
        avg_loss = total_loss / max(total_steps, 1)
        print(f"Validation loss: {avg_loss:.4f}")
        
        return {"val_loss": avg_loss}
    
    def save_checkpoint(self, name: Optional[str] = None):
        """Save model checkpoint"""
        if name is None:
            name = f"checkpoint-{self.global_step}"
        
        checkpoint_dir = self.output_dir / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(checkpoint_dir)
        else:
            torch.save(self.model.state_dict(), checkpoint_dir / "model.pt")
        
        # Save optimizer & scheduler
        torch.save({
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict() if self.lr_scheduler else None,
            "scaler": self.scaler.state_dict() if self.scaler else None,
            "global_step": self.global_step,
            "epoch": self.epoch,
        }, checkpoint_dir / "training_state.pt")
        
        print(f"Saved checkpoint: {checkpoint_dir}")
        
        # Track checkpoints
        self.checkpoints.append(checkpoint_dir)
        
        # Clean up old checkpoints
        if len(self.checkpoints) > self.save_total_limit:
            old_checkpoint = self.checkpoints.pop(0)
            if old_checkpoint.exists():
                import shutil
                shutil.rmtree(old_checkpoint)
                print(f"Removed old checkpoint: {old_checkpoint}")
    
    def save_training_stats(self):
        """Save training statistics"""
        stats_file = self.output_dir / "training_stats.json"
        with open(stats_file, "w") as f:
            json.dump(self.training_stats, f, indent=2)
        print(f"Saved training stats: {stats_file}")


def create_optimizer(model: nn.Module, lr: float = 3e-4, weight_decay: float = 0.01):
    """Create AdamW optimizer"""
    return AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=weight_decay,
        eps=1e-8,
    )


def create_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int = 500,
    num_training_steps: int = 10000,
):
    """Create cosine LR scheduler with warmup"""
    return get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )


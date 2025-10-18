"""SWDE dataset loader for JSON extraction"""

import json
from pathlib import Path
from typing import Dict, List, Optional
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer


class SWDEDataset(Dataset):
    """SWDE dataset for JSON extraction task"""
    
    def __init__(
        self,
        data_dir: str,
        vertical: str,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        split: str = "train",
    ):
        """
        Args:
            data_dir: Path to SWDE data directory
            vertical: One of ['university', 'restaurant', 'job']
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            split: Dataset split (train/val/test)
        """
        self.data_dir = Path(data_dir)
        self.vertical = vertical
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
        
        # Load samples
        self.samples = self._load_samples()
        
        print(f"Loaded {len(self.samples)} samples for {vertical} ({split})")
    
    def _load_samples(self) -> List[Dict]:
        """Load samples from disk"""
        vertical_dir = self.data_dir / self.vertical
        
        # For MVP-1: load dummy samples
        dummy_file = vertical_dir / "dummy_samples.json"
        if dummy_file.exists():
            with open(dummy_file) as f:
                samples = json.load(f)
            
            # Split samples (70/15/15)
            n = len(samples)
            train_end = int(0.7 * n)
            val_end = int(0.85 * n)
            
            if self.split == "train":
                return samples[:train_end] if train_end > 0 else samples[:1]
            elif self.split == "val":
                return samples[train_end:val_end] if val_end > train_end else samples[:1]
            else:  # test
                return samples[val_end:] if val_end < n else samples[:1]
        
        # TODO: Load real SWDE data when available
        return []
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample"""
        sample = self.samples[idx]
        
        html = sample["html"]
        gold = sample["gold"]
        
        # Create prompt
        prompt = self._create_prompt(html)
        
        # Create target (JSON string)
        target = json.dumps(gold, ensure_ascii=False)
        
        # Tokenize
        full_text = prompt + target
        
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        
        # Create labels (only compute loss on target, not prompt)
        labels = input_ids.clone()
        
        # Mask prompt tokens (set to -100 so they're ignored in loss)
        prompt_encoding = self.tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
        )
        prompt_len = prompt_encoding["input_ids"].shape[1]
        labels[:prompt_len] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "gold": gold,  # For verification
            "vertical": self.vertical,
        }
    
    def _create_prompt(self, html: str) -> str:
        """Create extraction prompt from HTML"""
        # Simple prompt for MVP-1
        prompt = f"""Extract structured information from the following HTML and return as JSON.

HTML:
{html}

JSON output:
"""
        return prompt


def create_swde_dataloaders(
    data_dir: str,
    verticals: List[str],
    tokenizer: PreTrainedTokenizer,
    batch_size: int = 1,
    max_length: int = 512,
    num_workers: int = 0,
):
    """
    Create dataloaders for SWDE dataset
    
    Args:
        data_dir: Path to SWDE data
        verticals: List of verticals to include
        tokenizer: Tokenizer
        batch_size: Batch size
        max_length: Max sequence length
        num_workers: Number of data loading workers
        
    Returns:
        (train_loader, val_loader, test_loader)
    """
    from torch.utils.data import DataLoader, ConcatDataset
    
    # Create datasets for each vertical
    train_datasets = []
    val_datasets = []
    test_datasets = []
    
    for vertical in verticals:
        train_datasets.append(
            SWDEDataset(data_dir, vertical, tokenizer, max_length, split="train")
        )
        val_datasets.append(
            SWDEDataset(data_dir, vertical, tokenizer, max_length, split="val")
        )
        test_datasets.append(
            SWDEDataset(data_dir, vertical, tokenizer, max_length, split="test")
        )
    
    # Concatenate datasets
    train_dataset = ConcatDataset(train_datasets)
    val_dataset = ConcatDataset(val_datasets)
    test_dataset = ConcatDataset(test_datasets)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    
    return train_loader, val_loader, test_loader


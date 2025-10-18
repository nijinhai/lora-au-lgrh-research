"""MBPP/HumanEval dataset loaders"""

from pathlib import Path
from typing import Dict, List, Optional
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizer
from datasets import load_from_disk, load_dataset


class MBPPDataset(Dataset):
    """MBPP dataset for code generation"""
    
    def __init__(
        self,
        data_dir: Optional[str] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        max_length: int = 512,
        split: str = "train",
        max_samples: Optional[int] = None,
    ):
        """
        Args:
            data_dir: Path to saved MBPP dataset (or None to download)
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            split: Dataset split
            max_samples: Limit number of samples (for testing)
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
        
        # Load dataset
        if data_dir and Path(data_dir).exists():
            self.dataset = load_from_disk(data_dir)[split]
        else:
            self.dataset = load_dataset("mbpp", "sanitized")[split]
        
        # Limit samples if needed
        if max_samples is not None:
            self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))
        
        print(f"Loaded {len(self.dataset)} MBPP samples ({split})")
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample"""
        sample = self.dataset[idx]
        
        # MBPP format:
        # - text: problem description
        # - code: solution code
        # - test_list: list of test assertions
        
        prompt = self._create_prompt(sample)
        target = sample["code"]
        
        # Tokenize
        full_text = prompt + target
        
        if self.tokenizer is not None:
            encoding = self.tokenizer(
                full_text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            
            input_ids = encoding["input_ids"].squeeze(0)
            attention_mask = encoding["attention_mask"].squeeze(0)
            
            # Create labels
            labels = input_ids.clone()
            
            # Mask prompt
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
                "test_list": sample["test_list"],
                "task_id": sample.get("task_id", idx),
            }
        else:
            # For inference without tokenizer
            return {
                "prompt": prompt,
                "code": target,
                "test_list": sample["test_list"],
                "task_id": sample.get("task_id", idx),
            }
    
    def _create_prompt(self, sample: Dict) -> str:
        """Create code generation prompt"""
        # MBPP uses 'prompt' field, not 'text'
        problem_text = sample.get('prompt', sample.get('text', ''))
        prompt = f"""Write a Python function to solve the following problem:

{problem_text}

Your code:
"""
        return prompt


class HumanEvalDataset(Dataset):
    """HumanEval dataset for code generation evaluation"""
    
    def __init__(
        self,
        data_dir: Optional[str] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        max_length: int = 512,
    ):
        """
        Args:
            data_dir: Path to saved HumanEval dataset
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load dataset
        if data_dir and Path(data_dir).exists():
            self.dataset = load_from_disk(data_dir)["test"]
        else:
            self.dataset = load_dataset("openai_humaneval")["test"]
        
        print(f"Loaded {len(self.dataset)} HumanEval samples")
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a single sample"""
        sample = self.dataset[idx]
        
        # HumanEval format:
        # - prompt: function signature + docstring
        # - canonical_solution: reference solution
        # - test: test code
        # - entry_point: function name
        
        prompt = sample["prompt"]
        
        if self.tokenizer is not None:
            encoding = self.tokenizer(
                prompt,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            
            return {
                "input_ids": encoding["input_ids"].squeeze(0),
                "attention_mask": encoding["attention_mask"].squeeze(0),
                "prompt": prompt,
                "test": sample["test"],
                "entry_point": sample["entry_point"],
                "task_id": sample["task_id"],
            }
        else:
            return {
                "prompt": prompt,
                "test": sample["test"],
                "entry_point": sample["entry_point"],
                "task_id": sample["task_id"],
                "canonical_solution": sample["canonical_solution"],
            }


def create_mbpp_dataloaders(
    data_dir: Optional[str] = None,
    tokenizer: Optional[PreTrainedTokenizer] = None,
    batch_size: int = 1,
    max_length: int = 512,
    max_train_samples: Optional[int] = None,
    num_workers: int = 0,
):
    """
    Create dataloaders for MBPP
    
    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_dataset = MBPPDataset(
        data_dir=data_dir,
        tokenizer=tokenizer,
        max_length=max_length,
        split="train",
        max_samples=max_train_samples,
    )
    
    val_dataset = MBPPDataset(
        data_dir=data_dir,
        tokenizer=tokenizer,
        max_length=max_length,
        split="validation",
    )
    
    test_dataset = MBPPDataset(
        data_dir=data_dir,
        tokenizer=tokenizer,
        max_length=max_length,
        split="test",
    )
    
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


def create_humaneval_dataloader(
    data_dir: Optional[str] = None,
    tokenizer: Optional[PreTrainedTokenizer] = None,
    batch_size: int = 1,
    max_length: int = 512,
    num_workers: int = 0,
):
    """Create dataloader for HumanEval (evaluation only)"""
    dataset = HumanEvalDataset(
        data_dir=data_dir,
        tokenizer=tokenizer,
        max_length=max_length,
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )


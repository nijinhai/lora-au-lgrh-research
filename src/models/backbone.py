"""Transformer backbone wrapper for Pythia model"""

import torch
import torch.nn as nn
from transformers import GPTNeoXForCausalLM, GPTNeoXConfig
from typing import Optional, Dict, Any


class TransformerBackbone(nn.Module):
    """
    Wrapper around Pythia (GPT-NeoX) model
    Provides clean interface for MVP-1 experiments
    """
    
    def __init__(
        self,
        model_name: str = "EleutherAI/pythia-160m",
        pretrained: bool = True,
        device: str = "cuda"
    ):
        """
        Args:
            model_name: HuggingFace model identifier
            pretrained: Load pretrained weights
            device: Device to load model on
        """
        super().__init__()
        
        self.model_name = model_name
        self.device = device
        
        # Load model
        if pretrained:
            self.model = GPTNeoXForCausalLM.from_pretrained(
                model_name,
                # Don't use torch_dtype for mixed precision training
                # FP16 will be handled by autocast
                low_cpu_mem_usage=True
            )
        else:
            config = GPTNeoXConfig.from_pretrained(model_name)
            self.model = GPTNeoXForCausalLM(config)
        
        self.model.to(device)
        
        # Cache config
        self.config = self.model.config
        self.d_model = self.config.hidden_size
        self.n_layers = self.config.num_hidden_layers
        self.n_heads = self.config.num_attention_heads
        self.vocab_size = self.config.vocab_size
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Forward pass
        
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            labels: [batch, seq_len] for loss calculation
            output_hidden_states: Return all layer hidden states
            output_attentions: Return attention weights
            
        Returns:
            Dictionary with:
                - logits: [batch, seq_len, vocab_size]
                - loss: scalar (if labels provided)
                - hidden_states: list of [batch, seq_len, d_model] (if requested)
                - attentions: list of attention weights (if requested)
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            **kwargs
        )
        
        result = {
            "logits": outputs.logits,
        }
        
        if labels is not None:
            result["loss"] = outputs.loss
        
        if output_hidden_states:
            result["hidden_states"] = outputs.hidden_states
        
        if output_attentions:
            result["attentions"] = outputs.attentions
        
        return result
    
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = True,
        **kwargs
    ) -> torch.Tensor:
        """
        Generate text
        
        Args:
            input_ids: [batch, seq_len]
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            do_sample: Use sampling vs greedy
            
        Returns:
            generated_ids: [batch, seq_len + new_tokens]
        """
        return self.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=self.model.config.eos_token_id,
            **kwargs
        )
    
    def get_layer(self, layer_idx: int) -> nn.Module:
        """Get a specific transformer layer"""
        return self.model.gpt_neox.layers[layer_idx]
    
    def get_embedding(self) -> nn.Embedding:
        """Get input embedding layer"""
        return self.model.gpt_neox.embed_in
    
    def get_lm_head(self) -> nn.Linear:
        """Get language model head"""
        return self.model.embed_out
    
    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing to save memory"""
        self.model.gradient_checkpointing_enable()
    
    def disable_gradient_checkpointing(self):
        """Disable gradient checkpointing"""
        self.model.gradient_checkpointing_disable()
    
    def freeze_base_model(self):
        """Freeze all base model parameters (for LoRA/adapter training)"""
        for param in self.model.parameters():
            param.requires_grad = False
    
    def unfreeze_base_model(self):
        """Unfreeze all base model parameters"""
        for param in self.model.parameters():
            param.requires_grad = True
    
    def get_num_parameters(self, only_trainable: bool = False) -> int:
        """Get number of parameters"""
        if only_trainable:
            return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in self.model.parameters())
    
    def save_pretrained(self, output_dir: str):
        """Save model"""
        self.model.save_pretrained(output_dir)
    
    def load_pretrained(self, model_dir: str):
        """Load model"""
        self.model = GPTNeoXForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        self.model.to(self.device)


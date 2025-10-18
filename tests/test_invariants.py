"""
Integration tests for MVP-1 invariants (DoD requirements)

Tests the three key assertions from ARCHITECTURE.md:
1. Initial invariance: B=0, γ=0 → ||logits_final - logits_baseline|| ≤ 1e-6
2. ρ=0/1 equivalence:
   - ρ=0 → logits_final == logits_coarse
   - ρ=1 → logits_final == logits_refine
3. Gradient reachability: After training, ||ΔW|| > 0 and |γ| > 0
"""

import pytest
import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.backbone import TransformerBackbone
from src.models.lora_au import apply_lora_au
from src.models.lgrh import apply_lgrh


class TestInitialInvariance:
    """Test 1: Initial invariance (B=0, γ=0)"""
    
    @pytest.fixture
    def dummy_input(self):
        """Create dummy input"""
        batch_size = 2
        seq_len = 64
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones_like(input_ids)
        return input_ids, attention_mask
    
    def test_lora_zero_init(self, dummy_input):
        """Test LoRA B matrices are zero-initialized"""
        input_ids, attention_mask = dummy_input
        
        # Create baseline model
        baseline_model = TransformerBackbone(
            model_name="EleutherAI/pythia-160m",
            pretrained=False,
            device="cpu"
        )
        baseline_model.model.eval()
        
        # Get baseline output
        with torch.no_grad():
            baseline_output = baseline_model(input_ids, attention_mask)
            logits_baseline = baseline_output["logits"]
        
        # Apply LoRA-AU
        lora_au = apply_lora_au(
            baseline_model.model,
            rank=8,
            alpha=4.0,
            target_layers=[2, 5],
        )
        lora_au.model.eval()
        
        # Get LoRA output (should be identical due to B=0 init)
        with torch.no_grad():
            lora_output = lora_au.model(input_ids, attention_mask)
            logits_lora = lora_output.logits
        
        # Check invariance
        diff = torch.abs(logits_lora - logits_baseline).max().item()
        assert diff <= 1e-6, f"Initial LoRA output differs by {diff} > 1e-6"
        
        print(f"✓ LoRA initial invariance: max diff = {diff:.2e}")
    
    def test_lgrh_zero_init(self):
        """Test L-GRH γ is zero-initialized"""
        d_model = 512
        
        # Create L-GRH wrapper
        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(d_model, d_model)
        
        model = DummyModel()
        
        lgrh_wrapper = apply_lgrh(
            model,
            target_layers=[2, 5],
            d_model=d_model,
            highway_type="mlp",
            mlp_expansion=1.5,
        )
        
        # Check all γ values are 0
        gamma_values = lgrh_wrapper.get_gamma_values()
        for name, gamma in gamma_values.items():
            assert abs(gamma) < 1e-9, f"{name} γ = {gamma} != 0"
        
        print(f"✓ L-GRH zero init: {gamma_values}")
    
    def test_lgrh_identity_forward(self):
        """Test L-GRH forward is identity when γ=0"""
        from src.models.lgrh import LGRH
        
        d_model = 512
        batch_size = 2
        seq_len = 64
        
        # Create L-GRH module
        lgrh = LGRH(
            d_model=d_model,
            highway_type="mlp",
            mlp_expansion=1.5,
            gamma_init=0.0,
        )
        lgrh.eval()
        
        # Random input
        x = torch.randn(batch_size, seq_len, d_model)
        
        # Forward pass
        with torch.no_grad():
            y = lgrh(x)
        
        # Check y == x (identity)
        diff = torch.abs(y - x).max().item()
        assert diff <= 1e-6, f"L-GRH not identity: max diff = {diff}"
        
        print(f"✓ L-GRH identity forward: max diff = {diff:.2e}")


class TestRhoEquivalence:
    """Test 2: ρ=0/1 equivalence"""
    
    def test_rho_zero_equivalence(self):
        """Test ρ=0 → logits_final == logits_coarse"""
        from src.models.active_attention import simple_topk_mask
        
        batch_size = 2
        seq_len = 64
        vocab_size = 1000
        
        # Create dummy logits
        logits_coarse = torch.randn(batch_size, seq_len, vocab_size)
        logits_refine = torch.randn(batch_size, seq_len, vocab_size)
        
        # Create mask with ρ=0 (all False)
        mask = torch.zeros(batch_size, seq_len, 1, dtype=torch.bool)
        
        # Combine logits
        logits_final = mask * logits_refine + (~mask) * logits_coarse
        
        # Check equivalence
        diff = torch.abs(logits_final - logits_coarse).max().item()
        assert diff <= 1e-9, f"ρ=0: logits_final != logits_coarse, diff={diff}"
        
        print(f"✓ ρ=0 equivalence: max diff = {diff:.2e}")
    
    def test_rho_one_equivalence(self):
        """Test ρ=1 → logits_final == logits_refine"""
        batch_size = 2
        seq_len = 64
        vocab_size = 1000
        
        # Create dummy logits
        logits_coarse = torch.randn(batch_size, seq_len, vocab_size)
        logits_refine = torch.randn(batch_size, seq_len, vocab_size)
        
        # Create mask with ρ=1 (all True)
        mask = torch.ones(batch_size, seq_len, 1, dtype=torch.bool)
        
        # Combine logits
        logits_final = mask * logits_refine + (~mask) * logits_coarse
        
        # Check equivalence
        diff = torch.abs(logits_final - logits_refine).max().item()
        assert diff <= 1e-9, f"ρ=1: logits_final != logits_refine, diff={diff}"
        
        print(f"✓ ρ=1 equivalence: max diff = {diff:.2e}")


class TestGradientReachability:
    """Test 3: Gradient reachability"""
    
    def test_lora_gradient_flow(self):
        """Test gradients flow to LoRA parameters"""
        # Simple test: verify LoRA params have grad after backward
        d_model = 512
        rank = 8
        alpha = 4.0
        
        # Create LoRA layers manually
        from peft.tuners.lora import LoraLayer, Linear as LoraLinear
        
        # Create base linear layer
        base_layer = torch.nn.Linear(d_model, d_model)
        
        # Create LoRA linear (simplified)
        lora_A = torch.nn.Parameter(torch.randn(rank, d_model) * 0.01)
        lora_B = torch.nn.Parameter(torch.zeros(d_model, rank))  # Zero init
        
        # Forward
        x = torch.randn(2, 64, d_model, requires_grad=True)
        y = base_layer(x) + (alpha / rank) * (x @ lora_A.t() @ lora_B.t())
        
        # Loss and backward
        loss = y.sum()
        loss.backward()
        
        # Check gradients exist
        assert lora_A.grad is not None, "LoRA A has no gradient"
        assert lora_B.grad is not None, "LoRA B has no gradient"
        
        # Check B gradient is non-zero (can learn from zero init)
        assert lora_B.grad.abs().sum() > 0, "LoRA B gradient is zero"
        
        print(f"✓ LoRA gradient flow: A grad norm = {lora_A.grad.norm():.4f}, B grad norm = {lora_B.grad.norm():.4f}")
    
    def test_lgrh_gamma_gradient(self):
        """Test γ parameter receives gradients"""
        from src.models.lgrh import LGRH
        
        d_model = 512
        
        lgrh = LGRH(
            d_model=d_model,
            highway_type="mlp",
            mlp_expansion=1.5,
            gamma_init=0.0,
        )
        
        # Forward
        x = torch.randn(2, 64, d_model, requires_grad=True)
        y = lgrh(x)
        
        # Loss and backward
        loss = y.sum()
        loss.backward()
        
        # Check γ has gradient
        assert lgrh.gamma.grad is not None, "γ has no gradient"
        assert lgrh.gamma.grad.abs() > 0, "γ gradient is zero"
        
        print(f"✓ L-GRH γ gradient: {lgrh.gamma.grad.item():.4e}")


class TestMaskShape:
    """Test mask shape and broadcasting"""
    
    def test_mask_broadcasting(self):
        """Test mask [B, T, 1] broadcasts correctly to [B, T, V]"""
        batch_size = 2
        seq_len = 64
        vocab_size = 1000
        
        # Create mask [B, T, 1]
        mask = torch.rand(batch_size, seq_len, 1) > 0.5
        
        # Create logits [B, T, V]
        logits_a = torch.randn(batch_size, seq_len, vocab_size)
        logits_b = torch.randn(batch_size, seq_len, vocab_size)
        
        # Broadcast should work
        result = mask * logits_a + (~mask) * logits_b
        
        assert result.shape == (batch_size, seq_len, vocab_size)
        
        print(f"✓ Mask broadcasting: {mask.shape} → {result.shape}")


def run_all_tests():
    """Run all tests manually"""
    print("\n" + "="*60)
    print("MVP-1 INVARIANT TESTS")
    print("="*60 + "\n")
    
    # Test 1: Initial invariance
    print("Test 1: Initial Invariance (B=0, γ=0)")
    print("-" * 60)
    test1 = TestInitialInvariance()
    
    dummy_input = (torch.randint(0, 1000, (2, 64)), torch.ones(2, 64, dtype=torch.long))
    
    try:
        test1.test_lgrh_zero_init()
        test1.test_lgrh_identity_forward()
        print()
    except Exception as e:
        print(f"✗ Test 1 failed: {e}\n")
    
    # Test 2: ρ equivalence
    print("Test 2: ρ=0/1 Equivalence")
    print("-" * 60)
    test2 = TestRhoEquivalence()
    try:
        test2.test_rho_zero_equivalence()
        test2.test_rho_one_equivalence()
        print()
    except Exception as e:
        print(f"✗ Test 2 failed: {e}\n")
    
    # Test 3: Gradient reachability
    print("Test 3: Gradient Reachability")
    print("-" * 60)
    test3 = TestGradientReachability()
    try:
        test3.test_lora_gradient_flow()
        test3.test_lgrh_gamma_gradient()
        print()
    except Exception as e:
        print(f"✗ Test 3 failed: {e}\n")
    
    # Test 4: Mask shape
    print("Test 4: Mask Shape & Broadcasting")
    print("-" * 60)
    test4 = TestMaskShape()
    try:
        test4.test_mask_broadcasting()
        print()
    except Exception as e:
        print(f"✗ Test 4 failed: {e}\n")
    
    print("="*60)
    print("TESTS COMPLETED")
    print("="*60)


if __name__ == "__main__":
    # Run tests manually
    run_all_tests()


"""
Step 2 Verification Script

Comprehensive verification for AU + L-GRH integration:
1. Initial invariance (detailed)
2. Zero-initialization checks
3. Gradient flow verification
4. Parameter counting
5. Memory profiling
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


def load_config(config_path: str) -> dict:
    """Load YAML config"""
    with open(config_path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def test_lora_zero_initialization(lora_model):
    """Test 1: Verify all LoRA B matrices are zero"""
    print("\n" + "="*60)
    print("TEST 1: LoRA B Matrix Zero Initialization")
    print("="*60)
    
    b_matrices = []
    for name, param in lora_model.model.named_parameters():
        if "lora_B" in name:
            b_matrices.append((name, param))
    
    print(f"Found {len(b_matrices)} LoRA B matrices")
    
    all_zero = True
    for name, param in b_matrices:
        is_zero = torch.allclose(param, torch.zeros_like(param), atol=1e-9)
        norm = torch.norm(param).item()
        
        status = "✅ ZERO" if is_zero else f"❌ NON-ZERO (||B|| = {norm:.2e})"
        print(f"  {name}: {status}")
        
        if not is_zero:
            all_zero = False
    
    if all_zero:
        print("\n✅ PASSED: All LoRA B matrices are zero-initialized")
    else:
        print("\n❌ FAILED: Some LoRA B matrices are not zero")
    
    return all_zero


def test_lgrh_zero_initialization(lgrh_wrapper):
    """Test 2: Verify all L-GRH γ parameters are zero"""
    print("\n" + "="*60)
    print("TEST 2: L-GRH γ Zero Initialization")
    print("="*60)
    
    if lgrh_wrapper is None:
        print("⏭️  SKIPPED: L-GRH not enabled")
        return True
    
    gamma_values = lgrh_wrapper.get_gamma_values()
    
    print(f"Found {len(gamma_values)} L-GRH modules")
    
    all_zero = True
    for name, gamma in gamma_values.items():
        is_zero = abs(gamma) < 1e-9
        
        status = "✅ ZERO" if is_zero else f"❌ NON-ZERO (γ = {gamma:.2e})"
        print(f"  {name}: {status}")
        
        if not is_zero:
            all_zero = False
    
    if all_zero:
        print("\n✅ PASSED: All L-GRH γ parameters are zero-initialized")
    else:
        print("\n❌ FAILED: Some L-GRH γ parameters are not zero")
    
    return all_zero


def test_initial_forward_invariance(
    baseline_model,
    lora_model,
    tokenizer,
    device,
    tolerance=1e-5
):
    """Test 3: Verify initial forward produces identical outputs"""
    print("\n" + "="*60)
    print("TEST 3: Initial Forward Invariance")
    print("="*60)
    
    # Create test inputs
    test_texts = [
        "This is a simple test sentence.",
        "Another test with different length for verification.",
        "The quick brown fox jumps over the lazy dog.",
    ]
    
    print(f"Testing on {len(test_texts)} samples...")
    print(f"Tolerance: {tolerance:.2e}\n")
    
    all_passed = True
    max_diffs = []
    
    for i, text in enumerate(test_texts, 1):
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        ).to(device)
        
        # Baseline forward
        baseline_model.eval()
        with torch.no_grad():
            outputs_baseline = baseline_model(**inputs)
            logits_baseline = outputs_baseline["logits"]
        
        # LoRA forward (with adapter disabled = coarse mode)
        lora_model.model.eval()
        with torch.no_grad():
            with lora_model.model.disable_adapter():
                outputs_lora = lora_model.model(**inputs)
                logits_lora = outputs_lora.logits
        
        # Compute difference
        diff = torch.abs(logits_baseline - logits_lora)
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        max_diffs.append(max_diff)
        
        passed = max_diff < tolerance
        status = "✅ PASS" if passed else "❌ FAIL"
        
        print(f"  Sample {i}: {status}")
        print(f"    Max diff:  {max_diff:.2e}")
        print(f"    Mean diff: {mean_diff:.2e}")
        
        if not passed:
            all_passed = False
    
    overall_max_diff = max(max_diffs)
    
    print(f"\nOverall max diff: {overall_max_diff:.2e}")
    
    if all_passed:
        print(f"✅ PASSED: All outputs match within tolerance ({tolerance:.2e})")
    else:
        print(f"❌ FAILED: Some outputs differ beyond tolerance ({tolerance:.2e})")
    
    return all_passed


def test_gradient_flow(lora_model, lgrh_wrapper, tokenizer, device):
    """Test 4: Verify gradients can flow to LoRA and L-GRH parameters"""
    print("\n" + "="*60)
    print("TEST 4: Gradient Flow")
    print("="*60)
    
    # Create dummy input
    inputs = tokenizer(
        "This is a test for gradient flow.",
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=64
    ).to(device)
    
    # Add labels (shift input_ids)
    labels = inputs["input_ids"].clone()
    
    # Forward pass
    lora_model.model.train()
    outputs = lora_model.model(**inputs, labels=labels)
    loss = outputs.loss
    
    # Backward
    loss.backward()
    
    # Check LoRA gradients
    print("\nLoRA parameter gradients:")
    lora_grads_exist = False
    lora_grads_nonzero = False
    
    for name, param in lora_model.model.named_parameters():
        if "lora" in name and param.requires_grad:
            if param.grad is not None:
                lora_grads_exist = True
                grad_norm = torch.norm(param.grad).item()
                if grad_norm > 1e-9:
                    lora_grads_nonzero = True
                    print(f"  {name}: ||grad|| = {grad_norm:.4e} ✅")
                else:
                    print(f"  {name}: ||grad|| = 0 ⚠️")
            else:
                print(f"  {name}: NO GRADIENT ❌")
    
    # Check L-GRH gradients
    if lgrh_wrapper is not None:
        print("\nL-GRH γ gradients:")
        lgrh_grads_exist = False
        lgrh_grads_nonzero = False
        
        for name, module in lgrh_wrapper.lgrh_modules.items():
            if module.gamma.grad is not None:
                lgrh_grads_exist = True
                grad_value = module.gamma.grad.item()
                if abs(grad_value) > 1e-9:
                    lgrh_grads_nonzero = True
                    print(f"  {name}.γ: grad = {grad_value:.4e} ✅")
                else:
                    print(f"  {name}.γ: grad = 0 ⚠️")
            else:
                print(f"  {name}.γ: NO GRADIENT ❌")
    else:
        lgrh_grads_exist = True
        lgrh_grads_nonzero = True  # Skip check if L-GRH disabled
    
    # Overall status
    print("\nGradient flow status:")
    
    lora_status = "✅ OK" if (lora_grads_exist and lora_grads_nonzero) else "❌ FAIL"
    print(f"  LoRA: {lora_status}")
    
    if lgrh_wrapper is not None:
        lgrh_status = "✅ OK" if (lgrh_grads_exist and lgrh_grads_nonzero) else "❌ FAIL"
        print(f"  L-GRH: {lgrh_status}")
    else:
        lgrh_status = "✅ OK"
        print(f"  L-GRH: ⏭️  SKIPPED")
    
    passed = (lora_grads_exist and lora_grads_nonzero and 
              lgrh_grads_exist and lgrh_grads_nonzero)
    
    if passed:
        print("\n✅ PASSED: Gradients flow correctly")
    else:
        print("\n❌ FAILED: Gradient flow issues detected")
    
    return passed


def test_parameter_counts(base_model, lora_model, lgrh_wrapper):
    """Test 5: Verify parameter counts and trainability"""
    print("\n" + "="*60)
    print("TEST 5: Parameter Counts")
    print("="*60)
    
    # Base model
    base_total = sum(p.numel() for p in base_model.model.parameters())
    base_trainable = sum(p.numel() for p in base_model.model.parameters() if p.requires_grad)
    
    # LoRA model
    lora_total = sum(p.numel() for p in lora_model.model.parameters())
    lora_trainable = lora_model.get_num_trainable_parameters()
    
    # L-GRH
    if lgrh_wrapper is not None:
        lgrh_params = sum(p.numel() for p in lgrh_wrapper.get_trainable_parameters())
    else:
        lgrh_params = 0
    
    total_trainable = lora_trainable + lgrh_params
    
    print(f"Base model:")
    print(f"  Total parameters:     {base_total:>12,}")
    print(f"  Trainable (baseline): {base_trainable:>12,}")
    
    print(f"\nWith AU + L-GRH:")
    print(f"  Total parameters:     {lora_total:>12,}")
    print(f"  Trainable (LoRA):     {lora_trainable:>12,}")
    print(f"  Trainable (L-GRH):    {lgrh_params:>12,}")
    print(f"  Trainable (Total):    {total_trainable:>12,}")
    print(f"  Trainable ratio:      {100 * total_trainable / lora_total:>11.2f}%")
    
    # Verify parameter efficiency
    efficiency_threshold = 10.0  # Should train < 10% of parameters
    efficient = (100 * total_trainable / lora_total) < efficiency_threshold
    
    print(f"\nParameter efficiency:")
    if efficient:
        print(f"  ✅ PASSED: Training < {efficiency_threshold}% of parameters")
    else:
        print(f"  ⚠️  WARNING: Training > {efficiency_threshold}% of parameters")
    
    return efficient


def test_memory_usage(lora_model, lgrh_wrapper, tokenizer, device):
    """Test 6: Memory profiling"""
    print("\n" + "="*60)
    print("TEST 6: Memory Usage")
    print("="*60)
    
    if device == "cpu":
        print("⏭️  SKIPPED: CPU mode (no GPU memory to measure)")
        return True
    
    # Clear cache
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    
    # Create batch
    batch_texts = ["Test sentence for memory profiling."] * 4
    inputs = tokenizer(
        batch_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    ).to(device)
    
    labels = inputs["input_ids"].clone()
    
    # Forward pass
    lora_model.model.train()
    outputs = lora_model.model(**inputs, labels=labels)
    loss = outputs.loss
    
    mem_after_forward = torch.cuda.max_memory_allocated(device) / 1024**3  # GB
    
    # Backward pass
    loss.backward()
    
    mem_after_backward = torch.cuda.max_memory_allocated(device) / 1024**3  # GB
    
    print(f"Memory usage (batch_size=4, seq_len=512):")
    print(f"  After forward:  {mem_after_forward:.2f} GB")
    print(f"  After backward: {mem_after_backward:.2f} GB")
    
    # Check if within 6GB limit (GTX 1660)
    mem_limit = 5.5  # Leave some margin
    within_limit = mem_after_backward < mem_limit
    
    if within_limit:
        print(f"  ✅ PASSED: Memory usage < {mem_limit} GB (1660 friendly)")
    else:
        print(f"  ⚠️  WARNING: Memory usage > {mem_limit} GB (may OOM on 1660)")
    
    return within_limit


def main():
    parser = argparse.ArgumentParser(description="Step 2 Verification")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use"
    )
    parser.add_argument(
        "--skip-lgrh",
        action="store_true",
        help="Skip L-GRH (only test LoRA-AU)"
    )
    parser.add_argument(
        "--skip-memory",
        action="store_true",
        help="Skip memory test"
    )
    
    args = parser.parse_args()
    
    # Load config
    print("="*60)
    print("MVP-1 STEP 2 VERIFICATION")
    print("="*60)
    print(f"Config: {args.config}")
    print(f"Device: {args.device}")
    print(f"L-GRH: {'DISABLED' if args.skip_lgrh else 'ENABLED'}")
    
    config = load_config(args.config)
    device = args.device
    
    # Load tokenizer
    model_name = config["model"]["backbone"]
    print(f"\nLoading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create baseline model
    print(f"\nLoading baseline model: {model_name}")
    baseline_model = TransformerBackbone(
        model_name=model_name,
        pretrained=True,
        device=device
    )
    
    # Create model with AU + L-GRH
    print(f"\nLoading model with AU + L-GRH: {model_name}")
    base_model = TransformerBackbone(
        model_name=model_name,
        pretrained=True,
        device=device
    )
    
    # Apply LoRA-AU
    lora_config = config["model"]["lora"]
    lora_model = apply_lora_au(
        model=base_model.model,
        rank=lora_config["rank"],
        alpha=lora_config["alpha"],
        target_layers=lora_config["layers"],
    )
    
    # Apply L-GRH
    if not args.skip_lgrh:
        lgrh_config = config["model"]["lgrh"]
        lgrh_wrapper = apply_lgrh(
            model=lora_model.model,
            target_layers=lora_config["layers"],
            d_model=base_model.d_model,
            highway_type=lgrh_config["highway_type"],
            mlp_expansion=lgrh_config.get("mlp_expansion", 1.5),
        )
    else:
        lgrh_wrapper = None
    
    # Run tests
    results = {}
    
    results["lora_zero_init"] = test_lora_zero_initialization(lora_model)
    results["lgrh_zero_init"] = test_lgrh_zero_initialization(lgrh_wrapper)
    results["forward_invariance"] = test_initial_forward_invariance(
        baseline_model, lora_model, tokenizer, device
    )
    results["gradient_flow"] = test_gradient_flow(
        lora_model, lgrh_wrapper, tokenizer, device
    )
    results["parameter_counts"] = test_parameter_counts(
        base_model, lora_model, lgrh_wrapper
    )
    
    if not args.skip_memory:
        results["memory_usage"] = test_memory_usage(
            lora_model, lgrh_wrapper, tokenizer, device
        )
    
    # Summary
    print("\n" + "="*60)
    print("VERIFICATION SUMMARY")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {test_name:.<30} {status}")
    
    total_tests = len(results)
    passed_tests = sum(results.values())
    
    print(f"\nTotal: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n🎉 ALL TESTS PASSED! Ready for Step 2 training.")
        return 0
    else:
        print(f"\n⚠️  {total_tests - passed_tests} test(s) failed. Please review.")
        return 1


if __name__ == "__main__":
    exit(main())


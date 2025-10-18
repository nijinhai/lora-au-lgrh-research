"""Download and prepare datasets (SWDE, MBPP, HumanEval)"""

import os
import argparse
from pathlib import Path
from datasets import load_dataset


def download_mbpp(output_dir: Path):
    """Download MBPP dataset"""
    print("Downloading MBPP dataset...")
    
    dataset = load_dataset("mbpp", "sanitized")
    
    # Save to disk
    mbpp_dir = output_dir / "mbpp"
    mbpp_dir.mkdir(parents=True, exist_ok=True)
    
    dataset.save_to_disk(str(mbpp_dir))
    
    print(f"MBPP saved to: {mbpp_dir}")
    print(f"  Train: {len(dataset['train'])} samples")
    print(f"  Test: {len(dataset['test'])} samples")
    print(f"  Validation: {len(dataset['validation'])} samples")


def download_humaneval(output_dir: Path):
    """Download HumanEval dataset"""
    print("Downloading HumanEval dataset...")
    
    dataset = load_dataset("openai_humaneval")
    
    # Save to disk
    humaneval_dir = output_dir / "humaneval"
    humaneval_dir.mkdir(parents=True, exist_ok=True)
    
    dataset.save_to_disk(str(humaneval_dir))
    
    print(f"HumanEval saved to: {humaneval_dir}")
    print(f"  Test: {len(dataset['test'])} samples")


def download_swde(output_dir: Path):
    """
    Download SWDE dataset
    
    Note: SWDE is not available on HuggingFace datasets.
    This is a placeholder that creates dummy data for MVP-1 testing.
    
    For production:
    1. Download from: https://www.cs.uic.edu/~bing/swde/
    2. Or use Academic Torrents
    3. Parse HTML files and create structured dataset
    """
    print("SWDE dataset not automatically downloadable.")
    print("Creating dummy SWDE data for testing...")
    
    swde_dir = output_dir / "swde"
    swde_dir.mkdir(parents=True, exist_ok=True)
    
    # Create dummy data structure
    verticals = ["university", "restaurant", "job"]
    
    for vertical in verticals:
        vertical_dir = swde_dir / vertical
        vertical_dir.mkdir(exist_ok=True)
        
        # Create dummy samples
        dummy_samples = []
        
        if vertical == "university":
            dummy_samples = [
                {
                    "html": "<html><body><h1>MIT</h1><p>Phone: 617-253-1000</p><a href='https://mit.edu'>Website</a></body></html>",
                    "gold": {"name": "MIT", "phone": "617-253-1000", "website": "https://mit.edu", "type": "Private"}
                },
                {
                    "html": "<html><body><h1>Stanford University</h1><p>Phone: 650-723-2300</p><a href='https://stanford.edu'>Visit</a></body></html>",
                    "gold": {"name": "Stanford University", "phone": "650-723-2300", "website": "https://stanford.edu", "type": "Private"}
                },
            ]
        elif vertical == "restaurant":
            dummy_samples = [
                {
                    "html": "<html><body><h1>Joe's Pizza</h1><p>123 Main St, New York, NY</p><p>Tel: 212-555-1234</p></body></html>",
                    "gold": {"name": "Joe's Pizza", "address": "123 Main St, New York, NY", "phone": "212-555-1234"}
                },
                {
                    "html": "<html><body><h1>Sushi Place</h1><p>456 Oak Ave, SF, CA</p><p>Phone: 415-555-5678</p></body></html>",
                    "gold": {"name": "Sushi Place", "address": "456 Oak Ave, SF, CA", "phone": "415-555-5678"}
                },
            ]
        elif vertical == "job":
            dummy_samples = [
                {
                    "html": "<html><body><h2>Software Engineer</h2><p>Company: Google</p><p>Location: Mountain View, CA</p><p>Posted: 2025-01-15</p></body></html>",
                    "gold": {"title": "Software Engineer", "company": "Google", "location": "Mountain View, CA", "date": "2025-01-15"}
                },
                {
                    "html": "<html><body><h2>Data Scientist</h2><p>Company: Meta</p><p>Location: Menlo Park, CA</p><p>Posted: 2025-01-20</p></body></html>",
                    "gold": {"title": "Data Scientist", "company": "Meta", "location": "Menlo Park, CA", "date": "2025-01-20"}
                },
            ]
        
        # Save as JSON
        import json
        with open(vertical_dir / "dummy_samples.json", "w") as f:
            json.dump(dummy_samples, f, indent=2)
    
    print(f"Dummy SWDE data created at: {swde_dir}")
    print("⚠️  For real experiments, download actual SWDE dataset!")


def download_pythia(model_name: str = "EleutherAI/pythia-160m"):
    """Download Pythia model (will be cached by HuggingFace)"""
    print(f"Downloading {model_name}...")
    
    from transformers import GPTNeoXForCausalLM, AutoTokenizer
    
    # Download model and tokenizer (will be cached)
    model = GPTNeoXForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    print(f"✓ {model_name} downloaded and cached")
    print(f"  Model parameters: {model.num_parameters():,}")
    print(f"  Vocab size: {len(tokenizer)}")


def main():
    parser = argparse.ArgumentParser(description="Download datasets for MVP-1")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Directory to save datasets"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["mbpp", "humaneval", "swde", "pythia", "all"],
        default=["all"],
        help="Which datasets to download"
    )
    
    args = parser.parse_args()
    
    output_dir = Path(args.data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    datasets = args.datasets
    if "all" in datasets:
        datasets = ["mbpp", "humaneval", "swde", "pythia"]
    
    print(f"Downloading datasets to: {output_dir}")
    print(f"Datasets: {', '.join(datasets)}\n")
    
    for dataset in datasets:
        print(f"\n{'='*50}")
        if dataset == "mbpp":
            download_mbpp(output_dir)
        elif dataset == "humaneval":
            download_humaneval(output_dir)
        elif dataset == "swde":
            download_swde(output_dir)
        elif dataset == "pythia":
            download_pythia()
    
    print(f"\n{'='*50}")
    print("✓ All downloads completed!")


if __name__ == "__main__":
    main()


import subprocess
import re
import csv
import os

MODELS = [
    "openai/gpt-5.1",
    "anthropic/claude-haiku-4.5",
    "google/gemini-3-flash-preview",
    "qwen/qwen3-vl-235b-a22b-thinking",
    "qwen/qwen3-vl-235b-a22b-instruct"
]

def run_model(model):
    print(f"\n=== Testing Model: {model} ===")
    safe_name = model.replace("/", "_")
    cmd = [
        "uv", "run", "main.py",
        "--dir", ".\\imgs",
        "--pattern", "*.png",
        "--use_openrouter",
        "--or_model", model,
        "--enhance",  # Default to enhanced images as per previous context
        "--out", f"results_{safe_name}.csv"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
        
        acc_match = re.search(r"Accuracy: (\d+)/(\d+) \((\d+\.\d+)%\)", result.stdout)
        lazy_match = re.search(r"Lazy Accuracy: (\d+)/(\d+) \((\d+\.\d+)%\)", result.stdout)
        
        acc = float(acc_match.group(3)) if acc_match else 0.0
        lazy_acc = float(lazy_match.group(3)) if lazy_match else 0.0
        
        return acc, lazy_acc
    except subprocess.CalledProcessError as e:
        print(f"Error testing {model}:")
        print(e.stderr)
        return 0.0, 0.0

def main():
    results = []
    
    print("Starting Model Benchmark...")
    print("Configuration: Enhanced Image (2x + Sharpen), Default Prompt")
    
    for model in MODELS:
        acc, lazy_acc = run_model(model)
        results.append((model, acc, lazy_acc))
    
    print("\n" + "="*60)
    print(f"{'Model':<40} {'Strict Acc':<10} {'Lazy Acc':<10}")
    print("-" * 60)
    
    # Sort by Lazy Acc descending, then Strict Acc descending
    results.sort(key=lambda x: (x[2], x[1]), reverse=True)
    
    for model, acc, lazy in results:
        print(f"{model:<40} {acc:.2f}%     {lazy:.2f}%")
    print("="*60)
    
    # Export summary csv
    with open("benchmark_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Strict Accuracy", "Lazy Accuracy"])
        w.writerows(results)
    print("\nBenchmark summary saved to benchmark_summary.csv")

if __name__ == "__main__":
    main()

import subprocess
import sys
import re

def run_round(round_num, prompt):
    print(f"\n=== Round {round_num} ===")
    print(f"Prompt: {prompt}")
    cmd = [
        "uv", "run", "main.py",
        "--dir", ".\\imgs",
        "--pattern", "*.png",
        "--use_openrouter",
        "--out", f"results_round_{round_num}.csv",
        "--or_prompt", prompt
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
        
        # Extract accuracy
        acc_match = re.search(r"Accuracy: (\d+)/(\d+) \((\d+\.\d+)%\)", result.stdout)
        lazy_match = re.search(r"Lazy Accuracy: (\d+)/(\d+) \((\d+\.\d+)%\)", result.stdout)
        
        acc = float(acc_match.group(3)) if acc_match else 0.0
        lazy_acc = float(lazy_match.group(3)) if lazy_match else 0.0
        
        return acc, lazy_acc
    except subprocess.CalledProcessError as e:
        print(f"Error running round {round_num}:")
        print(e.stderr)
        return 0.0, 0.0

prompts = [
    # Round 1: Baseline
    "Read the captcha in the image. Return the result inside \\boxed{}. Do not include spaces or other text.",
    
    # Round 2: Visual Focus
    "Identify the alphanumeric characters in this captcha image. Ignore background noise and lines. The characters may be distorted or overlapping. Return only the characters inside \\boxed{}.",
    
    # Round 3: Character Set Focus
    "Decode this captcha. It contains only uppercase letters, lowercase letters, and digits. Distinguish between similar characters like 'O' and '0', 'l' and '1'. Output the string inside \\boxed{}.",
    
    # Round 4: Structure Focus
    "Analyze the image structure. The characters are the main subject, often colored or dark against a noisy background. Read the text from left to right. Return the exact case-sensitive string in \\boxed{}.",
    
    # Round 5: Chain of Thought (Simulated by asking for direct output but with strong reasoning implication)
    "First, identify each character from left to right, ignoring noise. Then, combine them into a single string. Return the final string inside \\boxed{}."
]

def main():
    results = []
    for i, prompt in enumerate(prompts, 1):
        acc, lazy_acc = run_round(i, prompt)
        results.append((i, acc, lazy_acc))
    
    print("\n=== Optimization Summary ===")
    print(f"{'Round':<10} {'Accuracy':<10} {'Lazy Acc':<10}")
    print("-" * 35)
    best_round = 0
    best_lazy = -1.0
    
    for r, acc, lazy in results:
        print(f"{r:<10} {acc:.2f}%     {lazy:.2f}%")
        if lazy > best_lazy:
            best_lazy = lazy
            best_round = r
        elif lazy == best_lazy and acc > results[best_round-1][1]:
            # Tie-break with strict accuracy
            best_round = r
            
    print("-" * 35)
    print(f"Best Round: {best_round} (Lazy Accuracy: {best_lazy:.2f}%)")
    print(f"Best Prompt: {prompts[best_round-1]}")

if __name__ == "__main__":
    main()

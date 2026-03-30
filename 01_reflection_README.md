# Reflection Workflow (agentic_architectures/01_reflection_fixed.py)

## Overview

This project implements a self-reflection code generation pipeline using LangChain + Groq (or OpenRouter) models. It does 3 main steps:

1. `generator_node`: creates an initial Python code draft for a user request.
2. `critic_node`: analyzes the draft for logical issues and efficiency, outputs concise critique.
3. `refiner_node`: rewrites code based on critique, returns refined version.

The workflow is built with `langgraph` state graph and streams the execution through nodes.

## Key components

- `ChatOpenAI` model configuration (Groq or OpenRouter endpoint)
- Pydantic schema models:
  - `DraftCode`
  - `Critique`
  - `RefinedCode`
  - `CodeEvaluation` (optional scoring by a judge LLM)
- Main execution in `if __name__ == "__main__":` with sample request:
  - `"Write a Python function to find the missing number from a list of sequential integers."`

## Behavior

1. Start workflow.
2. Generator returns draft function (often sum-based math formula).
3. Critic adds concise feedback.
4. Refiner rewrites with improvements.
5. Outputs before/after and summary.
6. Evaluation block may be skipped if free-model token limits are reached.

## Example output snippets seen during testing

### Initial draft
```python
def find_missing_number(nums):
    n = len(nums) + 1
    expected_sum = n * (n + 1) // 2
    actual_sum = sum(nums)
    missing = expected_sum - actual_sum
    return missing
```

### Critique
- Simple but not robust for duplicates/invalid sets.
- Suggested improvement: use set-based consistency checks.

### Refined code
```python
def find_missing_number(nums):
    num_set = set(nums)
    n = len(nums) + 1
    expected_sum = n * (n + 1) // 2
    actual_sum = sum(num_set)
    missing = expected_sum - actual_sum
    return missing
```

## Groq API notes
- Set `OPENAI_BASE_URL=https://api.groq.com/openai/v1`
- Provide valid `OPENAI_API_KEY`
- Smaller models (e.g., `llama3-8b-8192`, `llama3-4b-8192`) often give more free-tier throughput.

## Limitations observed
- `LengthFinishReasonError` may occur if completion hits model max tokens.
- Mitigation: set smaller `max_tokens`, ask for concise outputs, and skip heavy evaluation in free tier.

## Usage

```bash
python agentic_architectures/01_reflection_fixed.py
```

Then inspect console output for the full reflection lifecycle and code evaluation status.

## Results
```
🚀 Starting Reflection workflow

--- 1. Generating Initial Draft ---
--- 2. Critiquing Draft ---
--- 3. Refining Code ---

✅ Reflection workflow complete!

Step 3.2: Before and After Analysis


Initial Draft
Explanation: The function uses an iterative approach to compute the nth Fibonacci number. It starts with the first two numbers 0 and 1 and updates them n-1 times,   
returning the nth value. This runs in O(n) time and O(1) space.
  1 def fibonacci(n):
  2     if n <= 0:
  3         raise ValueError('n must be positive')
  4     a, b = 0, 1
  5     for _ in range(n-1):
  6         a, b = b, a + b
  7     return b
Critique
Summary: The function correctly computes the nth Fibonacci number iteratively, handling invalid input by raising ValueError. It runs in O(n) time and O(1) space,    
which is optimal for this algorithm. No functional bugs are present.
Improvements Suggested:
  • Add a docstring and type hints for clarity.
  • Consider returning 0 for n==0 if a zero-indexed sequence is desired.
  • Use a while loop or generator for potential readability improvements.
Final Refined Code
Refinement Summary: Added type hints and a comprehensive docstring. Handled the edge case n == 0 by returning 0. Replaced the for loop with a while loop for clearer 
step‑by‑step decrement of n. The logic remains O(n) time and O(1) space, preserving efficiency.
   1 def fibonacci(n: int) -> int:
   2     """Return the *n*th Fibonacci number.
   3
   4     The sequence is defined as ``F(0) = 0`` and ``F(1) = 1`` with
   5     ``F(k) = F(k-1) + F(k-2)`` for ``k > 1``.
   6
   7     Parameters
   8     ----------
   9     n: int
  10         The index of the desired Fibonacci number. Must be a non‑negative
  11         integer.
  12
  13     Returns
  14     -------
  15     int
  16         The *n*th Fibonacci number.
  17
  18     Raises
  19     ------
  20     ValueError
  21         If ``n`` is negative.
  22     """
  23     if n < 0:
  24         raise ValueError("n must be non‑negative")
  25     if n == 0:
  26         return 0
  27     a, b = 0, 1
  28     while n > 1:
  29         a, b = b, a + b
  30         n -= 1
  31     return b
Step 3.3: Quantitative Evaluation (LLM-as-a-Judge)


Evaluating Initial Draft...

Initial Draft Scores:
  Correctness: 9/10
  Efficiency:  9/10
  Style:       8/10
  Justification: The function correctly computes the nth Fibonacci number for positive n, raising an error for non‑positive input. It runs in linear time with       
constant space, which is optimal for an iterative approach. Style is clean and concise, though a docstring and more explicit variable names could improve readability
slightly. Overall, the implementation is solid and efficient.

Evaluating Refined Code...

Refined Code Scores:
  Correctness: 10/10
  Efficiency:  8/10
  Style:       8/10
  Justification: The function correctly handles all valid inputs, raises ValueError for negatives, and computes Fibonacci iteratively in O(n) time and O(1) space.   
Style follows PEP8 with clear docstring and type hints, though indentation of the docstring could be improved.
Improvement Summary
  Correctness: +1 points
  Efficiency:  -1 points
  Style:       +0 points

Total Improvement: +0 points

⚠️  No significant improvement detected.
```
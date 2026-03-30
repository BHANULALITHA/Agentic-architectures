import os
import json
from typing import List, TypedDict, Optional
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

from rich.console import Console
from rich.markdown import Markdown
from rich.syntax import Syntax

load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Agentic Architecture - Reflection"

# Use Groq API
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    openai_api_base="https://api.groq.com/openai/v1",
    temperature=0.1,
    max_tokens=8000
)

console = Console()

class DraftCode(BaseModel):
    code: str = Field(description="The Python code generated to solve the user's request.")
    explanation: str = Field(description="A brief explanation of how the code works.")

class Critique(BaseModel):
    has_errors: bool = Field(description="Does the code have any potential bugs or logical errors?")
    is_efficient: bool = Field(description="Is the code written in an efficient and optimal way?")
    suggested_improvements: List[str] = Field(description="Specific, actionable suggestions for improving the code.")
    critique_summary: str = Field(description="A summary of the critique.")

class RefinedCode(BaseModel):
    refined_code: str = Field(description="The final, improved Python code.")
    refinement_summary: str = Field(description="A summary of the changes made based on the critique.")

class CodeEvaluation(BaseModel):
    correctness_score: int = Field(description="Score from 1-10 on whether the code is logically correct.")
    efficiency_score: int = Field(description="Score from 1-10 on the code's algorithmic efficiency.")
    style_score: int = Field(description="Score from 1-10 on code style and readability (PEP 8).")
    justification: str = Field(description="A brief justification for the scores.")

def generator_node(state):
    console.print("--- 1. Generating Initial Draft ---")
    generator_llm = llm.with_structured_output(DraftCode)
    
    prompt = f"""You are an expert Python programmer. Write a Python function to solve the following request.
    Provide a simple, clear implementation and an explanation.
    
    Request: {state['user_request']}
    """
    
    draft = generator_llm.invoke(prompt)
    return {"draft": draft.model_dump()}

def critic_node(state):
    console.print("--- 2. Critiquing Draft ---")
    critic_llm = llm.with_structured_output(Critique)
    
    code_to_critique = state['draft']['code']
    
    prompt = f"""You are an expert code reviewer. Analyze this code for bugs and efficiency.
    Keep your response concise.
    
    Code to Review:
    ```python
    {code_to_critique}
    ```
    """
    
    critique = critic_llm.invoke(prompt)
    return {"critique": critique.model_dump()}

def refiner_node(state):
    console.print("--- 3. Refining Code ---")
    refiner_llm = llm.with_structured_output(RefinedCode)
    
    draft_code = state['draft']['code']
    critique_suggestions = json.dumps(state['critique'], indent=2)
    
    prompt = f"""Rewrite this code implementing the suggested improvements.
    
    **Original Code:**
    ```python
    {draft_code}
    ```
    
    **Critique:**
    {critique_suggestions}
    """
    
    refined_code = refiner_llm.invoke(prompt)
    return {"refined_code": refined_code.model_dump()}

def evaluate_code(code_to_evaluate: str):
    """LLM-as-a-Judge: Evaluate code quality."""
    judge_llm = llm.with_structured_output(CodeEvaluation)
    
    prompt = f"""You are an expert judge of Python code. Evaluate the following function on a scale of 1-10 for correctness, efficiency, and style. Provide a brief justification.
    
    Code:
    ```python
    {code_to_evaluate}
    ```
    """
    
    return judge_llm.invoke(prompt)

class ReflectionState(TypedDict):
    user_request: str
    draft: Optional[dict]
    critique: Optional[dict]
    refined_code: Optional[dict]

graph_builder = StateGraph(ReflectionState)
graph_builder.add_node("generator", generator_node)
graph_builder.add_node("critic", critic_node)
graph_builder.add_node("refiner", refiner_node)

graph_builder.set_entry_point("generator")
graph_builder.add_edge("generator", "critic")
graph_builder.add_edge("critic", "refiner")
graph_builder.add_edge("refiner", END)

reflection_app = graph_builder.compile()

if __name__ == "__main__":
    user_request = "Write a Python function to find the nth Fibonacci number."
    initial_input = {"user_request": user_request}
    
    console.print(f"[bold cyan]🚀 Starting Reflection workflow[/bold cyan]\n")
    
    final_state = None
    for state_update in reflection_app.stream(initial_input, stream_mode="values"):
        final_state = state_update
    
    console.print("\n[bold green]✅ Reflection workflow complete![/bold green]\n")
    
    if final_state:
        # Step 3.2: Analyzing the 'Before and After'
        console.print(Markdown("## Step 3.2: Before and After Analysis"))
        console.print("\n")
        
        console.print(Markdown("### Initial Draft"))
        console.print(Markdown(f"**Explanation:** {final_state['draft']['explanation']}"))
        console.print(Syntax(final_state['draft']['code'], "python", theme="monokai", line_numbers=True))
        
        console.print(Markdown("\n### Critique"))
        console.print(Markdown(f"**Summary:** {final_state['critique']['critique_summary']}"))
        console.print(Markdown("**Improvements Suggested:**"))
        for improvement in final_state['critique']['suggested_improvements']:
            console.print(f"  • {improvement}")
        
        console.print(Markdown("\n### Final Refined Code"))
        console.print(Markdown(f"**Refinement Summary:** {final_state['refined_code']['refinement_summary']}"))
        console.print(Syntax(final_state['refined_code']['refined_code'], "python", theme="monokai", line_numbers=True))
        
        # Step 3.3: Quantitative Evaluation (LLM-as-a-Judge)
        console.print(Markdown("\n## Step 3.3: Quantitative Evaluation (LLM-as-a-Judge)"))
        console.print("\n")
        
        console.print("[bold]Evaluating Initial Draft...[/bold]")
        initial_eval = evaluate_code(final_state['draft']['code'])
        
        console.print("\n[bold cyan]Initial Draft Scores:[/bold cyan]")
        console.print(f"  Correctness: {initial_eval.correctness_score}/10")
        console.print(f"  Efficiency:  {initial_eval.efficiency_score}/10")
        console.print(f"  Style:       {initial_eval.style_score}/10")
        console.print(f"  Justification: {initial_eval.justification}")
        
        console.print("\n[bold]Evaluating Refined Code...[/bold]")
        refined_eval = evaluate_code(final_state['refined_code']['refined_code'])
        
        console.print("\n[bold green]Refined Code Scores:[/bold green]")
        console.print(f"  Correctness: {refined_eval.correctness_score}/10")
        console.print(f"  Efficiency:  {refined_eval.efficiency_score}/10")
        console.print(f"  Style:       {refined_eval.style_score}/10")
        console.print(f"  Justification: {refined_eval.justification}")
        
        # Calculate improvement
        console.print(Markdown("\n### Improvement Summary"))
        correctness_improvement = refined_eval.correctness_score - initial_eval.correctness_score
        efficiency_improvement = refined_eval.efficiency_score - initial_eval.efficiency_score
        style_improvement = refined_eval.style_score - initial_eval.style_score
        
        console.print(f"  Correctness: {'+' if correctness_improvement >= 0 else ''}{correctness_improvement} points")
        console.print(f"  Efficiency:  {'+' if efficiency_improvement >= 0 else ''}{efficiency_improvement} points")
        console.print(f"  Style:       {'+' if style_improvement >= 0 else ''}{style_improvement} points")
        
        total_improvement = correctness_improvement + efficiency_improvement + style_improvement
        console.print(f"\n[bold]Total Improvement: {'+' if total_improvement >= 0 else ''}{total_improvement} points[/bold]")
        
        if total_improvement > 0:
            console.print("\n[bold green]✅ Reflection successfully improved the code quality![/bold green]")
        else:
            console.print("\n[bold yellow]⚠️  No significant improvement detected.[/bold yellow]")

import json
import re

from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from transformers import pipeline

# LLM
generator = pipeline("text-generation", model="distilgpt2")


def llm_invoke(prompt: str) -> str:
    """Run the model and return ONLY the newly generated text (prompt stripped)."""
    result = generator(
        prompt,
        max_new_tokens=100,
        do_sample=True,
        pad_token_id=generator.tokenizer.eos_token_id,
    )
    full_text = result[0]["generated_text"]
    # pipeline() returns prompt + completion concatenated -> strip the prompt back off
    return full_text[len(prompt):].strip()


# State
class ReviewState(TypedDict):
    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: dict
    response: str


# JSON parser
def safe_json_parse(text: str) -> dict:
    """Pull the first {...} block out of free-form text and parse it.
    Falls back to {} if nothing valid is found (distilgpt2 isn't
    instruction-tuned, so it won't always emit clean JSON)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


# Nodes
def find_sentiment(state: ReviewState):
    prompt = f"""
Classify sentiment as positive or negative.

Review: {state['review']}

Return JSON: {{"sentiment":"positive"}}
"""
    response = llm_invoke(prompt)
    data = safe_json_parse(response)
    return {"sentiment": data.get("sentiment", "negative")}


def check_sentiment(state: ReviewState) -> str:
    return "positive_response" if state["sentiment"] == "positive" else "run_diagnosis"


def positive_response(state: ReviewState):
    prompt = f"Write thank you message for: {state['review']}"
    return {"response": llm_invoke(prompt)}


def run_diagnosis(state: ReviewState):
    prompt = f"""
Analyze review and return JSON:
{{
"issue_type": "...",
"tone": "...",
"urgency": "..."
}}

Review: {state['review']}
"""
    response = llm_invoke(prompt)
    return {"diagnosis": safe_json_parse(response)}


def negative_response(state: ReviewState):
    d = state["diagnosis"]
    prompt = f"Issue: {d}\nWrite helpful response."
    return {"response": llm_invoke(prompt)}


# Graph
graph = StateGraph(ReviewState)

graph.add_node("find_sentiment", find_sentiment)
graph.add_node("positive_response", positive_response)
graph.add_node("run_diagnosis", run_diagnosis)
graph.add_node("negative_response", negative_response)

graph.add_edge(START, "find_sentiment")
graph.add_conditional_edges(
    "find_sentiment",
    check_sentiment,
    {
        "positive_response": "positive_response",
        "run_diagnosis": "run_diagnosis",
    },
)
graph.add_edge("positive_response", END)
graph.add_edge("run_diagnosis", "negative_response")
graph.add_edge("negative_response", END)

workflow = graph.compile()

# Run
if __name__ == "__main__":
    result = workflow.invoke({
        "review": "App keeps freezing and login not working"
    })
    print(result)

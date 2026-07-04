# agents/manager.py
# ---------------------------------------------------------------
# Manager Agent — the first node in our graph
# Job: read the user's query, decide which experts are needed,
#      extract the ticker symbol
# Makes exactly ONE LLM call per run
# Uses stronger model (gpt-4o) because planning requires real judgment
# ---------------------------------------------------------------

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from graph import state
from graph.state import DebateState
from utils.config import MANAGER_MODEL


# ---------------------------------------------------------------
# Step 1: Define the shape of what we want the Manager LLM to return
# This is a Pydantic model — not TypedDict — because we need validation
# If the LLM tries to return wrong types, Pydantic throws an error immediately
# ---------------------------------------------------------------

class ManagerOutput(BaseModel):
    ticker: str = Field(description="Stock ticker symbol extracted from query e.g. NVDA")
    manager_plan: str = Field(description="Your reasoning about which experts are needed and why")
    experts_needed: list[str] = Field(description="List of expert names needed for this query")


# ---------------------------------------------------------------
# Step 2: The actual node function
# Input: full DebateState
# Output: dict of only the keys this node changes
# ---------------------------------------------------------------

def manager_node(state: DebateState) -> dict:
    """
    Manager node — reads query, decides which experts to use.
    In Step 1: always returns Financial Analyst + Risk Analyst.
    In Step 5: will dynamically decide based on the query.
    """

    # Initialize the LLM
    # temperature=0 means deterministic — same input always gives same output
    # good for planning/routing decisions where you want consistency
    llm = ChatOpenAI(model=MANAGER_MODEL, temperature=0)

    # .with_structured_output() forces the LLM to return exactly ManagerOutput shape
    # no extra text, no markdown, no "here is the JSON:" prefix
    # just the clean structured data we defined above
    structured_llm = llm.with_structured_output(ManagerOutput)

    # The prompt — tells Manager exactly what its job is
    # Note: we hardcode experts_needed for Step 1
    # In Step 5 we'll remove the hardcoding and let Manager decide freely
    # In manager.py — update the prompt section to say:
    prompt = f"""You are the Manager of an adversarial investment research debate engine.

    Your job: analyze the user's query and plan which expert analysts are needed.

    User query: {state["query"]}

    Always select all 5 experts for Step 2:
    - Financial Analyst
    - Technical Analyst  
    - Sentiment Analyst
    - News Analyst
    - Risk Analyst

    Extract the ticker symbol from the query.
    Write a brief plan explaining why these experts are relevant to this specific query.

    Return your response in the required structured format."""

    # Make the LLM call
    # result is a ManagerOutput object — access fields like result.ticker
    result = structured_llm.invoke(prompt)

    # Return ONLY the keys this node changes
    # LangGraph merges this dict back into the full state
    return {
        "ticker": result.ticker,
        "manager_plan": result.manager_plan,
        "experts_needed": result.experts_needed
    }
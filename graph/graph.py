# graph/graph.py
# ---------------------------------------------------------------
# Step 2: All 5 experts + 2-round debate loop
# Flow: Manager → 5 experts → should_continue? → loop or END
# ---------------------------------------------------------------

from langgraph.graph import StateGraph, START, END
from graph.state import DebateState
from agents.manager import manager_node
from agents.financial_analyst import financial_analyst_node
from agents.technical_analyst import technical_analyst_node
from agents.sentiment_analyst import sentiment_analyst_node
from agents.news_analyst import news_analyst_node
from agents.risk_analyst import risk_analyst_node
from agents.judge import judge_node
from agents.consensus import consensus_node


def increment_round(state: DebateState) -> dict:
    # Simply adds 1 to current_round and loops back
    return {"current_round": state["current_round"] + 1}


def should_continue(state: DebateState) -> str:
    if state["current_round"] < 3:
        return "continue"
    return "end"


def build_graph():
    graph = StateGraph(DebateState)

    # Add all nodes
    graph.add_node("manager", manager_node)
    graph.add_node("financial_analyst", financial_analyst_node)
    graph.add_node("technical_analyst", technical_analyst_node)
    graph.add_node("sentiment_analyst", sentiment_analyst_node)
    graph.add_node("news_analyst", news_analyst_node)
    graph.add_node("risk_analyst", risk_analyst_node)
    graph.add_node("increment_round", increment_round)
    graph.add_node("judge", judge_node)
    graph.add_node("consensus", consensus_node)

    # Straight edges
    graph.add_edge(START, "manager")
    graph.add_edge("manager", "financial_analyst")
    graph.add_edge("financial_analyst", "technical_analyst")
    graph.add_edge("technical_analyst", "sentiment_analyst")
    graph.add_edge("sentiment_analyst", "news_analyst")
    graph.add_edge("news_analyst", "risk_analyst")

    # Conditional edge after risk_analyst — loop or end
    graph.add_conditional_edges(
        "risk_analyst",
        should_continue,
        {
            "continue": "increment_round",
            "end": "judge"
        }
    )

    # After incrementing round, loop back to first expert
    graph.add_edge("increment_round", "financial_analyst")
    graph.add_edge("judge", "consensus")
    graph.add_edge("consensus", END)

    return graph.compile()


debate_graph = build_graph()
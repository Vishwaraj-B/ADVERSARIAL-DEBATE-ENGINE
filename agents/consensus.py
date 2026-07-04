# agents/consensus.py
# ---------------------------------------------------------------
# Consensus Formation Node
# Job: aggregate Judge scores into a traceable final verdict
# This is NOT a freeform LLM summary — it's structured math first,
# then LLM writes the verdict based on that math
# ---------------------------------------------------------------

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from graph.state import DebateState
from utils.config import MANAGER_MODEL


class ConsensusOutput(BaseModel):
    bull_case: str = Field(description="Strongest evidence-backed reasons to be bullish, citing specific high-scoring claims")
    bear_case: str = Field(description="Strongest evidence-backed reasons to be bearish, citing specific high-scoring claims")
    major_risks: list[str] = Field(description="List of specific risks raised during debate with evidence backing")
    confidence_level: str = Field(description="One of: high, medium, low, or contested")
    final_verdict: str = Field(description="Clear final verdict explaining the conclusion with traceable reasoning")
    consensus_reasoning: str = Field(description="Explicit explanation of HOW confidence was calculated from scores")


def consensus_node(state: DebateState) -> dict:
    """
    Consensus node — aggregates Judge scores into final verdict.
    Math happens first in Python — not in the LLM.
    LLM only writes the human-readable verdict based on the math.
    """

    judge_scores = state.get("judge_scores", [])
    expert_outputs = state.get("expert_outputs", [])

    if not judge_scores:
        return {
            "bull_case": "Insufficient data",
            "bear_case": "Insufficient data",
            "major_risks": [],
            "confidence_level": "low",
            "final_verdict": "Could not form consensus — no Judge scores available",
            "consensus_reasoning": "No scores to aggregate"
        }

    # ---------------------------------------------------------------
    # STEP 1 — Separate scores into bull and bear buckets
    # based on the position of the expert who made each claim for each claim
    # ---------------------------------------------------------------
    bull_scores = []
    bear_scores = []
    neutral_scores = []

    scored_claims = []  # for passing to LLM

    for score in judge_scores:
        direction = score.get("claim_direction", "neutral")
        final_score = score["final_score"]
    
        scored_claims.append({
            "claim_id": score["claim_id"],
            "expert": score["expert_name"],
            "position": direction,          # use claim direction, not expert position
            "claim": score["claim_text"][:100],
            "score": final_score,
            "confidence": score["confidence_cap"],
            "cross_verified": score["cross_verified"]
        })
    
        if direction == "bullish":
            bull_scores.append(final_score)
        elif direction == "bearish":
            bear_scores.append(final_score)
        else:
            neutral_scores.append(final_score)

    # ---------------------------------------------------------------
    # STEP 3 — Calculate averages
    # ---------------------------------------------------------------
    bull_avg = round(sum(bull_scores) / len(bull_scores), 2) if bull_scores else 0
    bear_avg = round(sum(bear_scores) / len(bear_scores), 2) if bear_scores else 0
    score_gap = round(abs(bull_avg - bear_avg), 2)

    total_claims = len(judge_scores)
    high_conf_claims = sum(1 for s in judge_scores if s["confidence_cap"] == "high")
    medium_conf_claims = sum(1 for s in judge_scores if s["confidence_cap"] == "medium")
    low_conf_claims = sum(1 for s in judge_scores if s["confidence_cap"] == "low")
    cross_verified_count = sum(1 for s in judge_scores if s["cross_verified"])

    # ---------------------------------------------------------------
    # STEP 4 — Determine confidence level from math
    # This is the traceable part — no vibes, no invented numbers
    # ---------------------------------------------------------------
    if score_gap < 5:
        # scores too close to call
        confidence_level = "contested"
        verdict_direction = "no clean consensus"
    elif score_gap < 15:
        confidence_level = "low"
        verdict_direction = "bullish" if bull_avg > bear_avg else "bearish"
    elif score_gap < 30:
        confidence_level = "medium"
        verdict_direction = "bullish" if bull_avg > bear_avg else "bearish"
    else:
        confidence_level = "high"
        verdict_direction = "bullish" if bull_avg > bear_avg else "bearish"

    # ---------------------------------------------------------------
    # STEP 5 — Build the math summary to show the LLM
    # LLM reads this and writes human-readable verdict
    # It cannot change the numbers — it only explains them
    # ---------------------------------------------------------------

    top_bull = sorted([c for c in scored_claims if c['position'] == 'bullish'], 
                       key=lambda x: x['score'], reverse=True)[:3]
    top_bear = sorted([c for c in scored_claims if c['position'] == 'bearish'], 
                       key=lambda x: x['score'], reverse=True)[:3]
    
    math_summary = f"""
DEBATE SCORE SUMMARY (computed from Judge scores — do not change these numbers):

Total claims scored: {total_claims}
High confidence claims: {high_conf_claims}
Medium confidence claims: {medium_conf_claims}
Low confidence claims: {low_conf_claims}
Cross-verified claims: {cross_verified_count}

Bull side average score: {bull_avg} (from {len(bull_scores)} claims)
Bear side average score: {bear_avg} (from {len(bear_scores)} claims)
Score gap: {score_gap}

Verdict direction from math: {verdict_direction}
Confidence level from math: {confidence_level}

Top scoring claims:
{chr(10).join([
    f"  [{c['score']}] {c['expert']} ({c['position']}): {c['claim']}"
    for c in sorted(scored_claims, key=lambda x: x['score'], reverse=True)[:5]
])}

Lowest scoring claims:
{chr(10).join([
    f"  [{c['score']}] {c['expert']} ({c['position']}): {c['claim']}"
    for c in sorted(scored_claims, key=lambda x: x['score'])[:3]
])}

Top bull claims:
{chr(10).join([f"  [{c['score']}] {c['claim']}" for c in top_bull])}

Top bear claims:
{chr(10).join([f"  [{c['score']}] {c['claim']}" for c in top_bear])}
"""

    prompt = f"""You are writing the final consensus report for an adversarial investment debate about {state['ticker']}.

The math has already been done. Your job is to write clear, human-readable sections 
based ONLY on the numbers below. Do NOT invent new scores or change the verdict direction.

{math_summary}

Original query: {state['query']}

Write:
1. bull_case: summarize the strongest bullish claims (highest scoring bull claims)
2. bear_case: summarize the strongest bearish claims (highest scoring bear claims)  
3. major_risks: list specific risks mentioned during debate that had evidence backing
4. confidence_level: use exactly '{confidence_level}' — do not change this
5. final_verdict: explain the verdict clearly, reference the score gap of {score_gap} 
   and why {verdict_direction} won on evidence quality
6. consensus_reasoning: show the math explicitly:
   "Bull avg: {bull_avg}, Bear avg: {bear_avg}, Gap: {score_gap}, 
    {cross_verified_count} cross-verified claims, verdict: {verdict_direction}"

If confidence_level is 'contested', the final_verdict must say this is genuinely 
contested and explain what both sides got right — do NOT force a fake conclusion."""

    llm = ChatOpenAI(model=MANAGER_MODEL, temperature=0)
    structured_llm = llm.with_structured_output(ConsensusOutput)
    result = structured_llm.invoke(prompt)

    return {
        "bull_case": result.bull_case,
        "bear_case": result.bear_case,
        "major_risks": result.major_risks,
        "confidence_level": confidence_level,  # use math result, not LLM's
        "final_verdict": result.final_verdict,
        "consensus_reasoning": f"Bull avg: {bull_avg} ({len(bull_scores)} claims) | Bear avg: {bear_avg} ({len(bear_scores)} claims) | Gap: {score_gap} | Cross-verified: {cross_verified_count} | Verdict: {verdict_direction} | Confidence: {confidence_level}"
    }
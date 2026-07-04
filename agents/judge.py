# agents/judge.py
# ---------------------------------------------------------------
# Judge Agent — scores individual CLAIMS, never agents
# Uses stronger model (gpt-4o) because evidence evaluation needs real judgment
# Runs once after all debate rounds are complete
# ---------------------------------------------------------------

import json
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from graph.state import DebateState, JudgeScore
from utils.config import JUDGE_MODEL


# ---------------------------------------------------------------
# Pydantic model for what Judge returns per claim
# ---------------------------------------------------------------

class ClaimScoreOutput(BaseModel):
    claim_id: str = Field(description="The claim_id from the original claim being scored")
    source_quality: int = Field(description="""Score 1-10 based on actual source type:
        9-10 = SEC filings, official earnings reports, exchange data
        7-8  = Reuters, Bloomberg, Financial Times, official company announcements
        4-6  = General news outlets, analyst reports
        1-3  = Social media, Reddit, Twitter, blogs, unverified sources""")
    recency: int = Field(description="""Score 1-10 based on how current the evidence is:
        9-10 = This week or current data
        7-8  = Last 2-4 weeks
        4-6  = Last 1-3 months
        1-3  = Older than 3 months or unclear date""")
    cross_verified: bool = Field(description="True ONLY if 2 or more independent sources support this exact claim. Single source = always False.")
    confidence_cap: str = Field(description="""One of: high, medium, low
        high   = cross_verified=True AND source_quality >= 7
        medium = single source OR source_quality 4-6
        low    = no real source, Tier 3 source for factual claim, or stale data""")
    reasoning: str = Field(description="One sentence explaining why you gave these scores")
    claim_direction: str = Field(description="bullish, bearish, or neutral — based on what this specific claim implies for the investment decision, regardless of which expert made it")


class JudgeOutput(BaseModel):
    scores: list[ClaimScoreOutput] = Field(description="One score per claim. Score EVERY claim from EVERY expert across ALL rounds.")


def judge_node(state: DebateState) -> dict:
    """
    Judge node — reads all claims from all experts across all rounds.
    Scores each claim independently on evidence quality.
    Never scores agents — only individual claims.
    """

    # Collect ALL claims from ALL expert outputs across ALL rounds
    all_claims = []
    for output in state["expert_outputs"]:
        for claim in output["claims"]:
            all_claims.append(claim)

    if not all_claims:
        return {"judge_scores": []}

    # Build a readable list of all claims for the Judge to evaluate
    claims_text = ""
    for i, claim in enumerate(all_claims):
        claims_text += f"""
Claim ID: {claim['claim_id']}
Expert: {claim['expert_name']}
Round: {claim['round_number']}
Claim: {claim['claim_text']}
Source cited: {claim['source_text']}
Self-reported tier: {claim['source_tier']}
---"""

    prompt = f"""You are a neutral Judge in an adversarial investment research debate.

Your job: score each individual claim below on EVIDENCE QUALITY only.
Do NOT score based on how convincing or confident the claim sounds.
Every claim MUST get a differentiated score — if all your scores look the same,
you are not doing your job correctly.

STRICT source quality rules — you MUST apply these exactly:
- If source_text starts with an expert name (Financial Analyst, Technical Analyst, 
  News Analyst, Sentiment Analyst, Risk Analyst) = score 1, confidence_cap = low.
  This is circular reasoning, not a real source.
- yfinance price/financial data = pulled from official exchange = score 8-9
- SEC filings, official earnings reports = score 9-10
- Reuters, Bloomberg, Financial Times = score 7-8
- The Guardian, CNBC, Yahoo Finance, Investing.com = score 5-6
- FinVid, StockInvest, SpotGamma, blogs = score 3-4
- Reddit, Twitter, Seeking Alpha comments, social media = score 1-2
- Placeholder or "no data available" text = score 1

STRICT recency rules:
- Current price/market data pulled today = score 9-10
- News from last 2 weeks = score 7-8
- News from last month = score 5-6
- News older than 1 month or unclear date = score 3-4
- Stale or undated source = score 1-2

Cross-verification rule:
- cross_verified = True if the claim's source_text contains 2 or more 
  independent external sources separated by ' AND '
  Example: "Reuters: X AND Bloomberg: Y" → cross_verified = True
- Look WITHIN the single claim's source_text field — not across multiple claims
- A single source = always False
- Another expert name as source = always False, score 1

Confidence cap rules — apply these exactly:
- high = cross_verified True AND source_quality >= 7
- medium = single source OR source_quality 4-6  
- low = source_quality <= 3 OR placeholder source OR social media for factual claim

You MUST give different scores to claims from different source types.
A yfinance claim and a FinVid blog claim CANNOT have the same source_quality score.

For each claim, also assign claim_direction: 
 'bullish' if this claim supports investing in the stock,
 'bearish' if it argues against investing,
 'neutral' if it's purely informational with no directional implication.

Here are all claims to score:
{claims_text}

Score every single claim independently. Differentiate scores based on source quality."""

    # Judge uses stronger model — evidence evaluation needs real judgment
    llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0)
    structured_llm = llm.with_structured_output(JudgeOutput)
    result = structured_llm.invoke(prompt)

    # Convert to JudgeScore TypedDicts and compute final_score
    judge_scores: list[JudgeScore] = []

    for score in result.scores:
        # Compute final score with cross-verification bonus
        final_score = round(
            score.source_quality * score.recency * (1.5 if score.cross_verified else 1.0),
            2
        )

        # Find the original claim to carry expert_name and claim_text forward
        original_claim = next(
            (c for c in all_claims if c["claim_id"] == score.claim_id),
            None
        )

        judge_score: JudgeScore = {
            "claim_id": score.claim_id,
            "expert_name": original_claim["expert_name"] if original_claim else "unknown",
            "claim_text": original_claim["claim_text"] if original_claim else "",
            "source_quality": score.source_quality,
            "recency": score.recency,
            "cross_verified": score.cross_verified,
            "confidence_cap": score.confidence_cap,
            "final_score": final_score,
            "reasoning": score.reasoning,
            "claim_direction": score.claim_direction
        }
        judge_scores.append(judge_score)

    return {"judge_scores": judge_scores}
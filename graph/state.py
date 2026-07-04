# graph/state.py
# ---------------------------------------------------------------
# This file defines the SHAPE of the shared debate notebook.
# Every node in our LangGraph reads from and writes to this state.
# Nothing in this file runs any logic — it's just a blueprint.
# ---------------------------------------------------------------

from typing import TypedDict, Annotated
import operator


class ExpertOutput(TypedDict):

    expert_name: str       # e.g. "Financial Analyst"
    expert_role: str       # e.g. "Analyzes revenue, margins, debt, earnings"
    round_number: int      # 1, 2, or 3 — which debate round this came from
    position: str          # "bullish", "bearish", or "neutral"
    claims: list           # list of individual claims made (each will be scored separately by Judge)
    sources: list          # list of sources cited — one per claim minimum
    raw_response: str      # full text response from the expert LLM call


class Claim(TypedDict):

    claim_id: str          # e.g. "round1_financial_claim2" — unique identifier
    expert_name: str       # who made this claim
    round_number: int      # which round
    claim_text: str        # the actual claim e.g. "NVDA revenue grew 40% YoY"
    source_text: str       # the source cited for this claim
    source_tier: int       # 1, 2, or 3 — assigned by Judge based on source type
    # Tier 1 = SEC filings, earnings reports
    # Tier 2 = Reuters, Bloomberg, major financial news
    # Tier 3 = Reddit, Twitter, social sentiment


class JudgeScore(TypedDict):
    claim_id: str         # matches claim_id from Claim
    expert_name: str      # who made this claim
    claim_text: str       # the claim being scored
    source_quality: int   # 1-10
    recency: int          # 1-10
    cross_verified: bool  # True only if 2+ independent sources agree
    confidence_cap: str   # "high", "medium", or "low"
    final_score: float    # source_quality * recency * (1.5 if cross_verified else 1.0)
    reasoning: str        # one sentence explaining the score
    claim_direction: str  # ADD THIS — "bullish", "bearish", or "neutral"
                          # Judge assigns this per claim, not per expert


class DebateState(TypedDict):
    # ---------------------------------------------------------------
    # THE MAIN STATE — this is the full debate notebook
    # Every node receives this entire dict and returns only the keys it changed
    # LangGraph merges the changes back in automatically
    # ---------------------------------------------------------------

    # --- Set at the very start, never changed ---
    query: str             # the user's question e.g. "Should I invest in NVDA?"
    ticker: str            # extracted ticker symbol e.g. "NVDA"

    # --- Set by Manager node ---
    manager_plan: str      # Manager's reasoning about what experts are needed and why
    experts_needed: list   # list of expert names Manager decided to use
    # e.g. ["Financial Analyst", "Risk Analyst"] in Step 1
    # e.g. ["Financial Analyst", "Technical Analyst", "Sentiment Analyst",
    #        "News Analyst", "Risk Analyst"] in Step 2+

    # --- Written to by experts across all 3 rounds ---
    # Annotated + operator.add = append, never overwrite
    # When Financial Analyst writes its output AND Risk Analyst writes its output,
    # BOTH get kept in this list — that's the reducer doing its job
    expert_outputs: Annotated[list, operator.add]

    # --- Written to by Judge after each round ---
    # Same reducer — each round's scores get appended, not overwritten
    judge_scores: Annotated[list, operator.add]

    # --- Tracks which round we're currently in ---
    current_round: int     # starts at 1, increments after all experts finish a round

    # --- Written to at the end by consensus node ---
    bull_case: str         # strongest evidence-backed reasons to be bullish
    bear_case: str         # strongest evidence-backed reasons to be bearish
    major_risks: list      # list of specific risks raised by Risk Analyst + others
    confidence_level: str  # "high", "medium", "low", or "contested"
    consensus_reasoning: str  # traceable explanation of HOW confidence was calculated
    # e.g. "12 claims scored. 4 high-confidence, 6 medium, 2 low.
    #        Bull claims averaged 7.2, Bear claims averaged 5.1.
    #        Verdict: cautious bullish with medium confidence."
    final_verdict: str     # the actual output the user sees
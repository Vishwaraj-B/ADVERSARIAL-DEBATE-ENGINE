# agents/financial_analyst.py
# ---------------------------------------------------------------
# Financial Analyst Agent
# Job: analyze company fundamentals — revenue, margins, debt, earnings
# Data: yfinance (3-5 years quarterly financials)
# Model: gpt-4o-mini (cheap, structured reasoning is enough here)
# ---------------------------------------------------------------

import json
import yfinance as yf
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from graph.state import DebateState, ExpertOutput, Claim
from utils.config import EXPERT_MODEL


# ---------------------------------------------------------------
# Pydantic model for what we want the LLM to return
# Same pattern as ManagerOutput — forces structured response
# ---------------------------------------------------------------

class ClaimOutput(BaseModel):
    claim_text: str = Field(description="The specific claim being made")
    source_text: str = Field(description="Exact source this claim comes from")
    source_tier: int = Field(description="1=SEC/official filing, 2=Major financial news, 3=Social/Reddit")

class FinancialAnalystOutput(BaseModel):
    position: str = Field(description="bullish, bearish, or neutral")
    claims: list[ClaimOutput] = Field(description="List of evidence-backed claims. Each claim MUST have a source.")
    raw_analysis: str = Field(description="Your full analysis in plain english")


# ---------------------------------------------------------------
# Helper function — fetches the data the Financial Analyst needs
# Kept separate from the node function so it's easy to test alone
# ---------------------------------------------------------------

def fetch_financial_data(ticker: str) -> dict:
    """
    Fetches fundamentals from yfinance.
    Returns a clean dict — if data is missing, says so explicitly.
    Never returns fake numbers.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        # Check if ticker actually exists and has data
        # yfinance returns an empty dict for invalid tickers
        if not info or "currentPrice" not in info:
            return {"error": f"Insufficient data for ticker {ticker}. May be delisted, foreign, or invalid."}

        # Pull only what Financial Analyst needs
        # Don't fetch price history — that's Technical Analyst's job
        data = {
            "ticker": ticker,
            "current_price": info.get("currentPrice", "N/A"),
            "market_cap": info.get("marketCap", "N/A"),
            "revenue_growth": info.get("revenueGrowth", "N/A"),
            "gross_margins": info.get("grossMargins", "N/A"),
            "debt_to_equity": info.get("debtToEquity", "N/A"),
            "trailing_pe": info.get("trailingPE", "N/A"),
            "forward_pe": info.get("forwardPE", "N/A"),
            "earnings_growth": info.get("earningsGrowth", "N/A"),
            "return_on_equity": info.get("returnOnEquity", "N/A"),
            "free_cashflow": info.get("freeCashflow", "N/A"),
        }

        # Get last 4 quarters of revenue from quarterly financials
        try:
            quarterly = stock.quarterly_financials
            if not quarterly.empty and "Total Revenue" in quarterly.index:
                revenues = quarterly.loc["Total Revenue"].head(4).to_dict()
                # Convert timestamps to strings so it's readable in the prompt
                data["quarterly_revenue"] = {str(k.date()): v for k, v in revenues.items()}
            else:
                data["quarterly_revenue"] = "N/A"
        except Exception:
            data["quarterly_revenue"] = "N/A"

        return data

    except Exception as e:
        return {"error": f"Failed to fetch data for {ticker}: {str(e)}"}


# ---------------------------------------------------------------
# The actual node function
# ---------------------------------------------------------------

def financial_analyst_node(state: DebateState) -> dict:
    """
    Financial Analyst node.
    Reads query + ticker from state.
    Fetches fundamentals from yfinance.
    Returns ExpertOutput with claims and sources.
    """

    ticker = state["ticker"]
    query = state["query"]
    round_number = state.get("current_round", 1)

    # Step 1 — fetch data
    financial_data = fetch_financial_data(ticker)

    # If data fetch failed, return a low-confidence output saying so
    # Never hallucinate numbers — this is the graceful failure from the prompt
    if "error" in financial_data:
        error_output: ExpertOutput = {
            "expert_name": "Financial Analyst",
            "round_number": round_number,
            "position": "neutral",
            "claims": [],
            "sources": [],
            "raw_response": financial_data["error"]
        }
        return {"expert_outputs": [error_output]}

    round_context = ""
    if round_number in [2, 3]:
        previous_round = round_number - 1
        previous_outputs = [
            o for o in state.get("expert_outputs", [])
            if o["round_number"] == previous_round and o["expert_name"] != "Financial Analyst"
        ]
        if previous_outputs:
            round_context = f"\n\nOther experts said in Round {previous_round}:\n"
            for output in previous_outputs:
                round_context += f"\n{output['expert_name']} ({output['position']}):\n"
                for claim in output["claims"]:
                    round_context += f"  - {claim['claim_text']}\n"
            round_context += f"""\nThis is Round {round_number} — you MUST directly address at least 2 specific claims made by other experts above. Do not repeat your previous claims. Start each claim with 'In response to [Expert Name]...' and use your data to agree, disagree, or add nuance to their specific point."""
    

    # Step 2 — build prompt with actual data
    # We pass the real numbers into the prompt so the LLM reasons about
    # THIS specific company, not generic knowledge about the ticker

    round2_rules = ""
    if round_number == 2:
        round2_rules = """
Round 2 specific rules:
- Do NOT repeat claims you already made in Round 1
- Every claim must start with 'In response to [Expert Name]...'
- You must engage with at least 2 other experts specific claims
- Use your data to either support or contradict what they said
- Never cite another expert in this debate as your source. Every claim must 
come from an independent external source. Citing another expert's claim 
as evidence scores 1/10 and will be rejected by the Judge.
"""

    round3_rules = ""
    if round_number == 3:
        round3_rules = """
Round 3 specific rules:
- You are a Financial Analyst. You ONLY have access to yfinance data.
- Do NOT cite news articles, CNBC, Reuters or any external source.
- Reflect ONLY on whether the financial metrics support your position.
- Stand by or adjust your position based purely on the numbers you have.
"""

    prompt = f"""You are a Financial Analyst in an adversarial investment research debate.

Your job: analyze the FUNDAMENTALS of {ticker} and take a clear position.

CRITICAL RULE — READ FIRST:
You may ONLY cite sources from the news data provided below.
You are FORBIDDEN from citing any other expert in this debate as a source.
If you write "Risk Analyst said..." or "Technical Analyst claimed..." as a source,
your claim scores 1/10 and is rejected. Every source must be an external news outlet.

Query being debated: {query}

Here is the actual financial data for {ticker}:
{json.dumps(financial_data, indent=2)}

Rules you MUST follow:
1. Every claim you make MUST cite a specific source from the data above
2. Do not make any claim you cannot back with the data provided
3. If data shows "N/A" for a field, do not make claims about that field
4. Take a clear position: bullish, bearish, or neutral — with reasoning
5. Make 3-5 specific claims maximum — quality over quantity
6. When citing sources, write human readable source names like:
   "NVDA earnings data via yfinance" or "NVDA quarterly financials via yfinance"
   Never cite raw field names like "revenue_growth: 0.852"
7. Note: your data comes from a single source (yfinance). Your claims will be 
capped at medium confidence. Focus on claim accuracy and specificity rather 
than trying to find a second source — you don't have one.


This is Round {round_number} of the debate.
Round 1: State your initial position and evidence clearly.
Round 2: Directly rebut other experts using financial data.
{round2_rules}
{round3_rules}
{round_context}
"""

    # Step 3 — call LLM with structured output
    llm = ChatOpenAI(model=EXPERT_MODEL, temperature=0.3)
    # temperature=0.3 here (not 0) — experts should have slight variation
    # in how they frame arguments, but still be mostly consistent
    structured_llm = llm.with_structured_output(FinancialAnalystOutput)
    result = structured_llm.invoke(prompt)

    # Step 4 — convert LLM output into proper Claim objects
    # claim_id format: round{n}_{expertname}_claim{n}
    claims: list[Claim] = []
    sources = []

    for i, claim in enumerate(result.claims):
        claim_obj: Claim = {
            "claim_id": f"round{round_number}_financial_claim{i+1}",
            "expert_name": "Financial Analyst",
            "round_number": round_number,
            "claim_text": claim.claim_text,
            "source_text": claim.source_text,
            "source_tier": claim.source_tier
        }
        claims.append(claim_obj)
        sources.append(claim.source_text)

    # Step 5 — build ExpertOutput
    expert_output: ExpertOutput = {
        "expert_name": "Financial Analyst",
        "round_number": round_number,
        "position": result.position,
        "claims": claims,
        "sources": sources,
        "raw_response": result.raw_analysis
    }

    # Return only the key this node changes
    # reducer appends this to existing expert_outputs list
    return {"expert_outputs": [expert_output]}
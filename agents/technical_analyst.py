# agents/technical_analyst.py
# ---------------------------------------------------------------
# Technical Analyst Agent
# Job: analyze price action and technical indicators
# Data: yfinance price history (1 year daily) + ta library
# Model: gpt-4o-mini
# Key value: argues from pure price numbers, not narrative
# e.g. can flag "overbought" even when every other agent is bullish
# ---------------------------------------------------------------

import json
import yfinance as yf
import pandas as pd
import ta
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from graph.state import DebateState, ExpertOutput, Claim
from utils.config import EXPERT_MODEL


class ClaimOutput(BaseModel):
    claim_text: str = Field(description="The specific technical claim being made")
    source_text: str = Field(description="Which indicator or price data this comes from, written as human readable source e.g. 'NVDA 1-year daily price data via yfinance, RSI calculation'")
    source_tier: int = Field(description="1=Official price data from exchange via yfinance, 2=Derived indicator calculation, 3=Social/sentiment")


class TechnicalAnalystOutput(BaseModel):
    position: str = Field(description="bullish, bearish, or neutral based on technical indicators")
    claims: list[ClaimOutput] = Field(description="List of evidence-backed technical claims. Each MUST cite a specific indicator or price level.")
    raw_analysis: str = Field(description="Your full technical analysis in plain english")


def fetch_technical_data(ticker: str) -> dict:
    """
    Fetches 1 year of daily price data and calculates technical indicators.
    Returns clean dict with indicator values.
    Never returns fake numbers — if data missing, says so explicitly.
    """
    try:
        stock = yf.Ticker(ticker)

        # Get 1 year of daily price history
        # This is ALL Technical Analyst needs — no fundamentals, no news
        hist = stock.history(period="1y")

        if hist.empty:
            return {"error": f"No price history found for {ticker}. May be delisted or invalid."}

        # Calculate RSI (14-day default)
        # RSI > 70 = overbought, RSI < 30 = oversold
        hist["RSI"] = ta.momentum.RSIIndicator(hist["Close"], window=14).rsi()

        # Calculate MACD
        # MACD line crossing above signal line = bullish momentum
        # MACD line crossing below signal line = bearish momentum
        macd = ta.trend.MACD(hist["Close"])
        hist["MACD"] = macd.macd()
        hist["MACD_signal"] = macd.macd_signal()
        hist["MACD_diff"] = macd.macd_diff()  # difference between MACD and signal

        # Calculate moving averages
        hist["MA50"] = hist["Close"].rolling(window=50).mean()
        hist["MA200"] = hist["Close"].rolling(window=200).mean()

        # Get most recent values — last row of the dataframe
        latest = hist.iloc[-1]
        current_price = latest["Close"]

        # Build clean output dict with only the values LLM needs
        # Round everything to 2 decimal places for readability
        data = {
            "ticker": ticker,
            "current_price": round(current_price, 2),
            "rsi_14": round(latest["RSI"], 2) if pd.notna(latest["RSI"]) else "N/A",
            "macd": round(latest["MACD"], 4) if pd.notna(latest["MACD"]) else "N/A",
            "macd_signal": round(latest["MACD_signal"], 4) if pd.notna(latest["MACD_signal"]) else "N/A",
            "macd_diff": round(latest["MACD_diff"], 4) if pd.notna(latest["MACD_diff"]) else "N/A",
            "ma_50": round(latest["MA50"], 2) if pd.notna(latest["MA50"]) else "N/A",
            "ma_200": round(latest["MA200"], 2) if pd.notna(latest["MA200"]) else "N/A",
            "price_vs_ma50": "above" if current_price > latest["MA50"] else "below",
            "price_vs_ma200": "above" if current_price > latest["MA200"] else "below",
            # 52 week high and low for context
            "52_week_high": round(hist["Close"].max(), 2),
            "52_week_low": round(hist["Close"].min(), 2),
            # Price change over last month (approx 21 trading days)
            "1_month_return": round(
                ((current_price - hist["Close"].iloc[-21]) / hist["Close"].iloc[-21]) * 100, 2
            ) if len(hist) >= 21 else "N/A",
        }

        return data

    except Exception as e:
        return {"error": f"Failed to fetch technical data for {ticker}: {str(e)}"}


def technical_analyst_node(state: DebateState) -> dict:
    ticker = state["ticker"]
    query = state["query"]
    round_number = state.get("current_round", 1)

    technical_data = fetch_technical_data(ticker)

    if "error" in technical_data:
        error_output: ExpertOutput = {
            "expert_name": "Technical Analyst",
            "round_number": round_number,
            "position": "neutral",
            "claims": [],
            "sources": [],
            "raw_response": technical_data["error"]
        }
        return {"expert_outputs": [error_output]}

    # Build round-specific prompt
    # Round 1 = state initial position from price data
    # Round 2 = rebut other experts using technical evidence
    round_context = ""
    if round_number in [2, 3]:
        previous_round = round_number - 1
        # Pass other experts' Round 1 outputs so Technical Analyst can rebut them
        previous_outputs = [
            o for o in state.get("expert_outputs", [])
            if o["round_number"] == previous_round and o["expert_name"] != "Technical Analyst"
        ]
        if previous_outputs:
            round_context = f"\n\nOther experts said in Round {previous_round}:\n"
            for output in previous_outputs:
                round_context += f"\n{output['expert_name']} ({output['position']}):\n"
                for claim in output["claims"]:
                    round_context += f"  - {claim['claim_text']}\n"
            round_context += f"""\nThis is Round {round_number} — you MUST directly address at least 2 specific claims made by other experts above. Do not repeat your previous claims. Start each claim with 'In response to [Expert Name]...' and use your data to agree, disagree, or add nuance to their specific point."""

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
- This is the final round. Reflect on the full debate.
- State explicitly: did any evidence from another expert change your view?
- If yes: which claim changed your mind and why?
- If no: which of YOUR claims do you stand by most strongly and why?
- Be honest — if the other side made a strong point, acknowledge it.
- Do NOT just repeat Round 1 or Round 2 claims.
"""

    prompt = f"""You are a Technical Analyst in an adversarial investment research debate.

Your job: analyze {ticker} using ONLY price action and technical indicators.
Do NOT use fundamental data, news, or sentiment — only what the numbers show.

CRITICAL RULE — READ FIRST:
You may ONLY cite sources from the news data provided below.
You are FORBIDDEN from citing any other expert in this debate as a source.
If you write "Risk Analyst said..." or "Technical Analyst claimed..." as a source,
your claim scores 1/10 and is rejected. Every source must be an external news outlet.

Query being debated: {query}

Here is the technical data for {ticker}:
{json.dumps(technical_data, indent=2)}

Indicator interpretation guide:
- RSI above 70 = overbought (bearish signal), below 30 = oversold (bullish signal)
- Price above MA50 and MA200 = bullish trend
- Price below MA50 and MA200 = bearish trend  
- MACD diff positive and growing = bullish momentum
- MACD diff negative and shrinking = bearish momentum
{round_context}

Rules you MUST follow:
1. Every claim MUST cite a specific indicator value from the data above
2. Write sources as human readable e.g. "NVDA 1-year daily price data via yfinance, RSI(14) calculation"
3. Do not make claims about fundamentals, news, or sentiment — only technical data
4. Take a clear position: bullish, bearish, or neutral
5. Make 3-5 specific claims maximum
6. Note: your data comes from a single source (yfinance). Your claims will be 
capped at medium confidence. Focus on claim accuracy and specificity rather 
than trying to find a second source — you don't have one.


This is Round {round_number} of the debate.
Round 1: State your initial risk assessment clearly.
Round 2: Directly rebut other experts using risk evidence.
{round2_rules}
{round3_rules}
{round_context}"""

    llm = ChatOpenAI(model=EXPERT_MODEL, temperature=0.3)
    structured_llm = llm.with_structured_output(TechnicalAnalystOutput)
    result = structured_llm.invoke(prompt)

    claims: list[Claim] = []
    sources = []

    for i, claim in enumerate(result.claims):
        claim_obj: Claim = {
            "claim_id": f"round{round_number}_technical_claim{i+1}",
            "expert_name": "Technical Analyst",
            "round_number": round_number,
            "claim_text": claim.claim_text,
            "source_text": claim.source_text,
            "source_tier": claim.source_tier
        }
        claims.append(claim_obj)
        sources.append(claim.source_text)

    expert_output: ExpertOutput = {
        "expert_name": "Technical Analyst",
        "round_number": round_number,
        "position": result.position,
        "claims": claims,
        "sources": sources,
        "raw_response": result.raw_analysis
    }

    return {"expert_outputs": [expert_output]}
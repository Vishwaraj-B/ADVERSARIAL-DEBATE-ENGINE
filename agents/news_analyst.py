# agents/news_analyst.py

import json
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from graph.state import DebateState, ExpertOutput, Claim
from utils.config import EXPERT_MODEL
from tavily import TavilyClient
import os


class ClaimOutput(BaseModel):
    claim_text: str = Field(description="The specific news claim being made")
    source_text: str = Field(description="Human readable source e.g. 'Reuters: NVDA earnings beat expectations via Tavily search'")
    source_tier: int = Field(description="1=Official company announcements or SEC filings, 2=Major news outlets like Reuters/Bloomberg, 3=Social media/Reddit/blogs")


class NewsAnalystOutput(BaseModel):
    position: str = Field(description="bullish, bearish, or neutral based on news analysis")
    claims: list[ClaimOutput] = Field(description="List of evidence-backed news claims. Each MUST cite a specific source.")
    raw_analysis: str = Field(description="Your full news analysis in plain english")


def fetch_news_data(ticker: str) -> dict:
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    results = client.search(
        query=f"{ticker} stock news 2026",
        max_results=5,
        search_depth="advanced"  # change from basic to advanced
    )
    return {
        "ticker": ticker,
        "news_results": results["results"]
    }


def news_analyst_node(state: DebateState) -> dict:
    ticker = state["ticker"]
    query = state["query"]
    round_number = state.get("current_round", 1)

    news_data = fetch_news_data(ticker)

    if "error" in news_data:
        error_output: ExpertOutput = {
            "expert_name": "News Analyst",
            "round_number": round_number,
            "position": "neutral",
            "claims": [],
            "sources": [],
            "raw_response": news_data["error"]
        }
        return {"expert_outputs": [error_output]}

    round_context = ""
    if round_number in [2, 3]:
        previous_round = round_number - 1
        previous_outputs = [
            o for o in state.get("expert_outputs", [])
            if o["round_number"] == previous_round and o["expert_name"] != "News Analyst"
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

    prompt = f"""You are a News Analyst in an adversarial investment research debate.

Your job: analyze {ticker} using ONLY recent news articles.
Do NOT use price action, technical indicators, or fundamental data.

CRITICAL RULE — READ FIRST:
You may ONLY cite sources from the news data provided below.
You are FORBIDDEN from citing any other expert in this debate as a source.
If you write "Risk Analyst said..." or "Technical Analyst claimed..." as a source,
your claim scores 1/10 and is rejected. Every source must be an external news outlet.

Query being debated: {query}

Here is the news data for {ticker}:
{json.dumps(news_data, indent=2)}

Rules you MUST follow:
1. Every claim MUST cite a specific news article title or source from the data above
2. Write sources as human readable e.g. "Reuters: NVDA earnings beat expectations via Tavily search"
3. Only analyze news from the last 2 weeks — flag any older articles as stale
4. Do not make claims about price action or fundamentals — only what news implies
5. Take a clear position: bullish, bearish, or neutral
6. Make 3-5 specific claims maximum
7. When citing sources, include the publication date if visible AND attempt to cite 
   2 independent sources separated by ' AND '.
   Example: 'Reuters: NVDA export restrictions (May 2026) via Tavily search AND 
   Bloomberg: NVDA chip ban impact (June 2026) via Tavily search'
   Single-source claims are always capped at medium confidence by the Judge.

"If you can verify a claim with 2 independent sources, cite both in source_text 
separated by ' AND '. Example: 'Reuters: NVDA export ban AND The Guardian: NVDA 
China chip restrictions'. Do not search for more than 2 sources per claim. 
Two independent sources is enough for high confidence."

This is Round {round_number} of the debate.
Round 1: State your initial position from news evidence clearly.
Round 2: Directly rebut other experts using news evidence.
{round2_rules}
{round3_rules} 
{round_context}"""

    llm = ChatOpenAI(model=EXPERT_MODEL, temperature=0.3)
    structured_llm = llm.with_structured_output(NewsAnalystOutput)
    result = structured_llm.invoke(prompt)

    claims: list[Claim] = []
    sources = []

    for i, claim in enumerate(result.claims):
        claim_obj: Claim = {
            "claim_id": f"round{round_number}_news_claim{i+1}",
            "expert_name": "News Analyst",
            "round_number": round_number,
            "claim_text": claim.claim_text,
            "source_text": claim.source_text,
            "source_tier": claim.source_tier
        }
        claims.append(claim_obj)
        sources.append(claim.source_text)

    expert_output: ExpertOutput = {
        "expert_name": "News Analyst",
        "round_number": round_number,
        "position": result.position,
        "claims": claims,
        "sources": sources,
        "raw_response": result.raw_analysis
    }

    return {"expert_outputs": [expert_output]}
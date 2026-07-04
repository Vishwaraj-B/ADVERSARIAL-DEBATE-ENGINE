# main.py

from utils.config import setup_langsmith
from graph.graph import debate_graph

setup_langsmith()


def run_debate(query: str):
    initial_state = {
        "query": query,
        "ticker": "",
        "manager_plan": "",
        "experts_needed": [],
        "expert_outputs": [],
        "current_round": 1,
        "judge_scores": [],
        "bull_case": "",
        "bear_case": "",
        "major_risks": [],
        "confidence_level": "",
        "final_verdict": "",
        "consensus_reasoning": ""
    }

    print(f"\n{'='*60}")
    print(f"DEBATE QUERY: {query}")
    print(f"{'='*60}\n")

    result = debate_graph.invoke(initial_state)

    print(f"TICKER: {result['ticker']}")
    print(f"MANAGER PLAN:\n{result['manager_plan']}\n")

    # Print outputs grouped by round
    for round_num in [1, 2, 3]:
        print(f"\n{'='*60}")
        print(f"ROUND {round_num}")
        print(f"{'='*60}")

        round_outputs = [
            o for o in result["expert_outputs"]
            if o["round_number"] == round_num
        ]

        for output in round_outputs:
            print(f"\n--- {output['expert_name']} --- Position: {output['position']}")
            for claim in output["claims"]:
                print(f"  • {claim['claim_text']}")
                print(f"    Source: {claim['source_text']} (Tier {claim['source_tier']})")

    
    # add this after the round printing loop in run_debate()

    print(f"\n{'='*60}")
    print("JUDGE SCORES — per claim")
    print(f"{'='*60}")

    for score in result["judge_scores"]:
    # find the original claim to get its source
        original_claim = next(
            (c for output in result["expert_outputs"] 
             for c in output["claims"] 
             if c["claim_id"] == score["claim_id"]),
            None
        )
        source_text = original_claim["source_text"] if original_claim else "unknown"
    
        print(f"\nClaim ID: {score['claim_id']}")
        print(f"Expert: {score['expert_name']}")
        print(f"Claim: {score['claim_text'][:80]}...")
        print(f"Source: {source_text}")
        print(f"Source Quality: {score['source_quality']}/10 | Recency: {score['recency']}/10 | Cross-verified: {score['cross_verified']}")
        print(f"Confidence: {score['confidence_cap']} | Final Score: {score['final_score']}")
        print(f"Reasoning: {score['reasoning']}")

    # add after Judge scores section
    print(f"\n{'='*60}")
    print("FINAL CONSENSUS")
    print(f"{'='*60}")
    print(f"\nConfidence Level: {result['confidence_level'].upper()}")
    print(f"\nBull Case:\n{result['bull_case']}")
    print(f"\nBear Case:\n{result['bear_case']}")
    print(f"\nMajor Risks:")
    for risk in result["major_risks"]:
        print(f"  • {risk}")
    print(f"\nFinal Verdict:\n{result['final_verdict']}")
    print(f"\nConsensus Math:\n{result['consensus_reasoning']}")
    
    return result


if __name__ == "__main__":
    run_debate("Should I invest in NVDA?")
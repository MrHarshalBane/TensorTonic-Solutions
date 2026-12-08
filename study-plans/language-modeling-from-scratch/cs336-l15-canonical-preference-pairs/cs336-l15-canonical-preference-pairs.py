def canonical_preference_pairs(records: list[dict]) -> dict:
    pairs = []
    
    for record in records:
        prompt_id = record["prompt_id"]
        ranked_candidates = sorted(record["candidates"], key=lambda c: c["rank"])
        
        n = len(ranked_candidates)
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append({
                    "prompt_id": prompt_id,
                    "winner_id": ranked_candidates[i]["id"],
                    "loser_id": ranked_candidates[j]["id"]
                })
                
    return {"pairs": pairs}

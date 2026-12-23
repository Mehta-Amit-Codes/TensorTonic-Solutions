
def canonical_preference_pairs(records: list) -> dict:
    pairs = []

    for record in records:
        prompt_id = record["prompt_id"]
        candidates = record["candidates"]
        n = len(candidates)

        # Place candidates directly according to their rank.
        ranked = [None] * n

        for candidate in candidates:
            ranked[candidate["rank"] - 1] = candidate["id"]

        # Generate all winner-loser pairs.
        for i in range(n - 1):
            winner_id = ranked[i]

            for j in range(i + 1, n):
                pairs.append({
                    "prompt_id": prompt_id,
                    "winner_id": winner_id,
                    "loser_id": ranked[j]
                })

    return {"pairs": pairs}

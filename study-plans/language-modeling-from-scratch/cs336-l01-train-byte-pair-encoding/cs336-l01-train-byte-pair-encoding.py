import heapq
from collections import Counter

def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    tok = [bytes([i]) for i in range(256)]          # tok[id] = byte string of the token
    # Heap key that makes a min-heap yield the *greater* byte string first:
    # negate every byte and end with 0 (so a longer string beats its own prefix).
    inv = [(-i, 0) for i in range(256)]
    merges = []

    # Identical strings behave identically: keep one copy with a weight.
    freq = Counter(s.encode("utf-8") for s in corpus)
    seqs = [list(b) for b in freq]
    weights = list(freq.values())

    # counts[pair] = weighted occurrences; where[pair] = indices of sequences containing it.
    counts = {}
    where = {}
    for si, seq in enumerate(seqs):
        w = weights[si]
        for p in zip(seq, seq[1:]):
            counts[p] = counts.get(p, 0) + w
            where.setdefault(p, set()).add(si)

    # Lazy max-heap ordered by (count desc, left bytes desc, right bytes desc, ids asc).
    # Counts of existing pairs only ever decrease (a merge creates brand-new pairs
    # only), so a stale entry always overstates its count and is fixed when popped.
    heap = [(-c, inv[a], inv[b], a, b) for (a, b), c in counts.items()]
    heapq.heapify(heap)

    while len(tok) < vocab_size and heap:
        # Pop until the top entry is up to date.
        while heap:
            negc, _, _, a, b = heap[0]
            cur = counts.get((a, b), 0)
            if cur == 0:
                heapq.heappop(heap)                  # pair no longer exists
            elif cur != -negc:
                heapq.heapreplace(heap, (-cur, inv[a], inv[b], a, b))   # lazy decrease
            else:
                break
        if not heap:
            break
        _, _, _, a, b = heapq.heappop(heap)
        best = (a, b)

        new_id = len(tok)
        tok.append(tok[a] + tok[b])
        inv.append(tuple(-x for x in tok[new_id]) + (0,))
        merges.append([a, b, new_id])

        fresh = set()                                # new pairs created this round
        # Only sequences containing the pair need to be touched.
        for si in list(where[best]):
            seq = seqs[si]
            w = weights[si]
            # Retract this sequence's old pair contributions.
            for p in zip(seq, seq[1:]):
                c = counts[p] - w
                if c:
                    counts[p] = c
                else:
                    del counts[p]
            for p in set(zip(seq, seq[1:])):
                s = where[p]
                s.discard(si)
                if not s:
                    del where[p]
            # Left-to-right, non-overlapping replacement.
            out = []
            i, n = 0, len(seq)
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seqs[si] = out
            # Add the new pair contributions.
            for p in zip(out, out[1:]):
                counts[p] = counts.get(p, 0) + w
                where.setdefault(p, set()).add(si)
                if p[0] == new_id or p[1] == new_id:
                    fresh.add(p)
        for p in fresh:
            heapq.heappush(heap, (-counts[p], inv[p[0]], inv[p[1]], p[0], p[1]))

    vocab = [[i, list(tok[i])] for i in range(256, len(tok))]
    return {"vocab": vocab, "merges": merges}
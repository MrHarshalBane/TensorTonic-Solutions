from collections import Counter

def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    # Return early if no new tokens can be added
    if vocab_size <= 256 or not corpus:
        return {"vocab": [], "merges": []}

    # Map each token ID to its tuple of raw byte values (0..255 initially)
    token_bytes: dict[int, tuple[int, ...]] = {i: (i,) for i in range(256)}
    
    # Encode each string independently into UTF-8 byte IDs (preserves input corpus)
    sequences: list[list[int]] = [list(s.encode("utf-8")) for s in corpus]

    vocab: list[list] = []
    merges: list[list[int]] = []
    next_id = 256

    while next_id < vocab_size:
        # 1. Count overlapping adjacent pairs within each sequence
        pair_counts: Counter[tuple[int, int]] = Counter()
        for seq in sequences:
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += 1

        # Stop if no adjacent pairs remain
        if not pair_counts:
            break

        # 2. Pick highest frequency; break ties by (left_bytes, right_bytes)
        best_pair = max(
            pair_counts.keys(),
            key=lambda p: (pair_counts[p], token_bytes[p[0]], token_bytes[p[1]]),
        )
        left_id, right_id = best_pair

        # 3. Record the new token and merge rule
        new_bytes = token_bytes[left_id] + token_bytes[right_id]
        token_bytes[next_id] = new_bytes
        vocab.append([next_id, list(new_bytes)])
        merges.append([left_id, right_id, next_id])

        # 4. Replace matches left-to-right without overlap
        new_sequences: list[list[int]] = []
        for seq in sequences:
            merged_seq: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i < n - 1 and seq[i] == left_id and seq[i + 1] == right_id:
                    merged_seq.append(next_id)
                    i += 2  # Advance by 2 to prevent overlapping replacements
                else:
                    merged_seq.append(seq[i])
                    i += 1
            new_sequences.append(merged_seq)

        sequences = new_sequences
        next_id += 1

    return {"vocab": vocab, "merges": merges}

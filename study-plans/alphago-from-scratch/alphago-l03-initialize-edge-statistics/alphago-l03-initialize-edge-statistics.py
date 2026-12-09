import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict[str, np.ndarray]:
    # Ensure computation is done in float64 without modifying input arrays
    logits = np.asarray(policy_logits, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)
    num_actions = logits.shape[0]
    
    # Initialize P with zeros
    P = np.zeros(num_actions, dtype=np.float64)
    
    # Extract only legal logits to compute the numerically stable softmax
    legal_logits = logits[mask]
    max_legal_logit = np.max(legal_logits)
    
    exp_logits = np.exp(legal_logits - max_legal_logit)
    P[mask] = exp_logits / np.sum(exp_logits)
    
    # Initialize N, W, and Q with zeros of their required dtypes
    N = np.zeros(num_actions, dtype=np.int64)
    W = np.zeros(num_actions, dtype=np.float64)
    Q = np.zeros(num_actions, dtype=np.float64)
    
    return {"N": N, "W": W, "Q": Q, "P": P}

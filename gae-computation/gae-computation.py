def gae(
    rewards: list[float], values: list[float], gamma: float, lam: float
) -> list[float]:
    T = len(rewards)
    advantages = [0.0] * T
    running_gae = 0.0

    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running_gae = delta + gamma * lam * running_gae
        advantages[t] = float(running_gae)

    return advantages

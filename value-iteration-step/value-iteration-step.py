def value_iteration_step(values: list[float], transitions: list[list[list[float]]], rewards: list[list[float]], gamma: float) -> list[float]:
    num_states = len(values)
    num_actions = len(rewards[0])
    new_values = []

    for s in range(num_states):
        best_action_value = float('-inf')
        
        for a in range(num_actions):
            # Expected future value: sum over s' of T(s, a, s') * V(s')
            expected_future_value = sum(
                transitions[s][a][s_next] * values[s_next]
                for s_next in range(num_states)
            )
            
            # Bellman backup for action a: R(s, a) + gamma * expected_future_value
            q_value = rewards[s][a] + gamma * expected_future_value
            
            if q_value > best_action_value:
                best_action_value = q_value
                
        new_values.append(float(best_action_value))

    return new_values

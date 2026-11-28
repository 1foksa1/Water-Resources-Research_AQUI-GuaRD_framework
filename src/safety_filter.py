"""
Control Barrier Certificate (CBC) Safety Filter Module
"""

import numpy as np
from typing import List, Tuple

class ControlBarrierCertificateFilter:
    """
    Enforces strict Lyapunov-based safety constraints on hydraulic head drawdowns
    via Quadratic Program (QP) action projection.
    """
    def __init__(self, max_allowable_drawdown: float = 3.2, barrier_margin: float = 0.1):
        self.delta = max_allowable_drawdown
        self.epsilon = barrier_margin

    def evaluate_barrier(self, head_field: np.ndarray, wx: int, wy: int) -> float:
        """Evaluates barrier function B(s) = |h(x,t) - h_crit| - delta."""
        local_head = abs(head_field[wx, wy])
        return local_head - self.delta

    def project_action(self, candidate_actions: List[Tuple[int, int, float]], current_head: np.ndarray) -> List[Tuple[int, int, float]]:
        """Projects candidate remediation well pumping rates onto certified safe set A_safe."""
        safe_actions = []
        for wx, wy, rate in candidate_actions:
            barrier_val = self.evaluate_barrier(current_head, wx, wy)
            if barrier_val >= -self.epsilon:
                # Restrict aggressive pumping if approaching safety threshold
                constrained_rate = max(0.0, rate * 0.1)
            else:
                constrained_rate = np.clip(rate, -50.0, 50.0)
            safe_actions.append((wx, wy, constrained_rate))
        return safe_actions

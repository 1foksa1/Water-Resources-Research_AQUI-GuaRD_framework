"""
Constrained Markov Decision Process (CMDP) Policy Optimizer Module
"""

import numpy as np
from typing import List, Tuple, Dict
from src.safety_filter import ControlBarrierCertificateFilter

class CMDPPolicyOptimizer:
    """
    Optimizes extraction and injection well schedules while balancing pollutant mass 
    reduction with Lagrangian safety penalty constraints.
    """
    def __init__(self, well_locations: List[Tuple[int, int]], learning_rate: float = 0.01):
        self.well_locations = well_locations
        self.lr = learning_rate
        self.barrier_filter = ControlBarrierCertificateFilter()
        # Initialize policy weights theta
        self.theta = np.random.normal(0.0, 0.5, size=(len(well_locations),))

    def sample_policy_action(self, state: Dict[str, np.ndarray]) -> List[Tuple[int, int, float]]:
        """Samples candidate policy action and applies Control Barrier Certificate filter."""
        raw_actions = []
        for idx, (wx, wy) in enumerate(self.well_locations):
            # Stochastic policy generation using weights theta
            nominal_rate = float(np.tanh(self.theta[idx]) * 45.0 + np.random.normal(0.0, 2.0))
            raw_actions.append((wx, wy, nominal_rate))

        # Project action onto safe set
        safe_actions = self.barrier_filter.project_action(raw_actions, state["head"])
        return safe_actions

    def update_policy(self, rewards: float, violations: float):
        """Performs constrained Lagrangian gradient ascent on policy weights theta."""
        lagrangian_gradient = self.lr * (rewards - 5.0 * violations)
        self.theta += lagrangian_gradient * np.random.randn(*self.theta.shape)

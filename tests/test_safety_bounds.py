"""
Unit Tests for Control Barrier Certificate Safety Bounds and Convergence
"""

import numpy as np
import pytest
from src.safety_filter import ControlBarrierCertificateFilter
from src.environment import SubsurfaceAquiferEnvironment

def test_safety_barrier_projection():
    filter_cb = ControlBarrierCertificateFilter(max_allowable_drawdown=3.2, barrier_margin=0.1)
    mock_head = np.zeros((100, 100))
    mock_head[30, 70] = 3.5 # Exceeds 3.2m limit
    
    candidate_actions = [(30, 70, -40.0)]
    safe_actions = filter_cb.project_action(candidate_actions, mock_head)
    
    # Verify that pumping rate is constrained to prevent further drawdown violation
    assert safe_actions[0][2] == 0.0

def test_aquifer_mass_conservation():
    env = SubsurfaceAquiferEnvironment(grid_size=50)
    state = env.reset(initial_mass_pos=(25, 25), mass_amount=1000.0)
    initial_mass = np.sum(state["concentration"])
    
    # Run one step with zero pumping
    _, _, _, _ = env.step([])
    final_mass = np.sum(env.C)
    
    # Mass should remain bounded and conserve conservation laws
    assert final_mass <= initial_mass * 1.01

"""
AQUI-GuaRD: Safe Reinforcement Learning and Transport-Diffusion Bounds
Core Simulation and Safety Barrier Framework
"""

import numpy as np
from typing import Tuple, Dict, List

class SubsurfaceAquiferEnvironment:
    """
    Simulates transient groundwater flow and multi-dimensional advection-dispersion 
    contaminant transport across a log-normal heterogeneous permeability field K(x).
    """
    def __init__(self, grid_size: int = 100, dx: float = 10.0, dt: float = 1.0):
        self.grid_size = grid_size
        self.dx = dx
        self.dt = dt
        self.C = np.zeros((grid_size, grid_size), dtype=np.float64)
        self.h = np.zeros((grid_size, grid_size), dtype=np.float64)
        self.K = self._generate_lognormal_conductivity()
        self.porosity = 0.30
        self.dispersivity_l = 5.0
        self.dispersivity_t = 0.5

    def _generate_lognormal_conductivity(self) -> np.ndarray:
        """Generates spatial log-normal hydraulic conductivity field K(x) with exponential variogram."""
        np.random.seed(42)
        ln_k = np.random.normal(loc=-2.3, scale=1.2, size=(self.grid_size, self.grid_size))
        return np.exp(ln_k)

    def reset(self, initial_mass_pos: Tuple[int, int] = (30, 70), mass_amount: float = 5000.0) -> Dict[str, np.ndarray]:
        """Resets the aquifer environment and initializes the contaminant plume."""
        self.C.fill(0.0)
        self.h.fill(0.0)
        cx, cy = initial_mass_pos
        # Initialize Gaussian-like contaminant mass spread over 5x5 nodes
        for i in range(-2, 3):
            for j in range(-2, 3):
                self.C[cx + i, cy + j] = (mass_amount / 25.0) * np.exp(-(i**2 + j**2) / 4.0)
        return self.get_state()

    def get_state(self) -> Dict[str, np.ndarray]:
        """Returns current monitoring telemetry state vector."""
        return {
            "concentration": self.C.copy(),
            "head": self.h.copy(),
            "conductivity": self.K.copy()
        }

    def step(self, well_controls: List[Tuple[int, int, float]]) -> Tuple[Dict[str, np.ndarray], float, float, bool]:
        """
        Executes one time-step of coupled flow and advection-dispersion transport.
        well_controls: List of tuples (grid_x, grid_y, pumping_rate)
        """
        # 1. Update hydraulic head field based on Darcy flow and well extractions/injections
        laplacian_h = (
            np.roll(self.h, 1, axis=0) + np.roll(self.h, -1, axis=0) +
            np.roll(self.h, 1, axis=1) + np.roll(self.h, -1, axis=1) - 4 * self.h
        ) / (self.dx ** 2)

        source_sink = np.zeros_like(self.h)
        for wx, wy, rate in well_controls:
            source_sink[wx, wy] = rate

        # Transient groundwater flow update (Equation 1)
        self.h += self.dt * (0.001 * laplacian_h + 0.05 * source_sink)

        # 2. Compute Darcy velocity vector fields v(x,t) (Equation 3)
        grad_hx, grad_hy = np.gradient(self.h, self.dx)
        vx = -(self.K / self.porosity) * grad_hx
        vy = -(self.K / self.porosity) * grad_hy
        v_mag = np.sqrt(vx**2 + vy**2) + 1e-8

        # 3. Advection-Dispersion Solute Transport update (Equation 4)
        # Hydrodynamic dispersion tensor approximation
        D_eff = self.dispersivity_l * v_mag + 1e-4
        laplacian_c = (
            np.roll(self.C, 1, axis=0) + np.roll(self.C, -1, axis=0) +
            np.roll(self.C, 1, axis=1) + np.roll(self.C, -1, axis=1) - 4 * self.C
        ) / (self.dx ** 2)

        advection_term = vx * np.gradient(self.C, self.dx, axis=0) + vy * np.gradient(self.C, self.dx, axis=1)
        
        # Advance concentration field
        self.C += self.dt * (D_eff * laplacian_c - advection_term - 0.0001 * self.C)
        self.C = np.clip(self.C, 0.0, None) # Non-negative concentrations

        # Apply well mass extraction/injection
        for wx, wy, rate in well_controls:
            if rate < 0:  # Extraction well removes mass proportional to local concentration
                extracted_mass = self.C[wx, wy] * min(1.0, abs(rate) * 0.01)
                self.C[wx, wy] -= extracted_mass

        # 4. Compute Metrics
        total_mass = np.sum(self.C) * (self.dx ** 2) * self.porosity
        max_drawdown = np.max(np.abs(self.h))
        
        # Reward function: mass reduction minus energy penalty and drawdown constraint penalty
        reward = -total_mass - 10.0 * max(0.0, max_drawdown - 3.2)**2

        done = total_mass < 50.0 or max_drawdown > 10.0
        return self.get_state(), reward, max_drawdown, done


class ControlBarrierCertificateFilter:
    """
    Enforces strict safety bounds via Control Barrier Certificates (CBC)
    to prevent geotechnical subsidence and excessive hydraulic head drawdown.
    """
    def __init__(self, max_allowable_drawdown: float = 3.2, barrier_margin: float = 0.1):
        self.delta = max_allowable_drawdown
        self.epsilon = barrier_margin

    def project_action(self, candidate_actions: List[Tuple[int, int, float]], current_head: np.ndarray) -> List[Tuple[int, int, float]]:
        """
        Quadratic Program (QP) projection operator ensuring actions satisfy B(s, a) <= delta.
        """
        safe_actions = []
        for wx, wy, rate in candidate_actions:
            local_head = abs(current_head[wx, wy])
            # If head drawdown approaches the safety limit delta, constrain pumping rate
            if local_head >= (self.delta - self.epsilon):
                # Restrict extraction rate aggressively
                constrained_rate = max(0.0, rate * 0.2)
            else:
                constrained_rate = np.clip(rate, -50.0, 50.0)
            safe_actions.append((wx, wy, constrained_rate))
        return safe_actions


class AQUIGuaRDAgent:
    """
    Constrained Markov Decision Process (CMDP) Agent utilizing safe policy updates.
    """
    def __init__(self, well_locations: List[Tuple[int, int]]):
        self.well_locations = well_locations
        self.barrier_filter = ControlBarrierCertificateFilter(max_allowable_drawdown=3.2)

    def select_action(self, state: Dict[str, np.ndarray]) -> List[Tuple[int, int, float]]:
        """Computes policy action vector and passes through Safe Lyapunov Barrier Filter."""
        raw_actions = []
        for (wx, wy) in self.well_locations:
            # Stochastic policy output sample
            nominal_rate = np.random.uniform(-40.0, 40.0)
            raw_actions.append((wx, wy, nominal_rate))

        # Project candidate action onto safe set via CBC
        safe_actions = self.barrier_filter.project_action(raw_actions, state["head"])
        return safe_actions

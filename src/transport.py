"""
Advection-Dispersion-Reaction Transport and Sorption Kinetics Module
"""

import numpy as np

class ReactiveTransportModel:
    """
    Computes hydrodynamic dispersion tensor components and non-linear sorption kinetics
    (Freundlich isotherms and retardation factors).
    """
    def __init__(self, alpha_l: float = 5.0, alpha_t: float = 0.5, bulk_density: float = 1.6):
        self.alpha_l = alpha_l
        self.alpha_t = alpha_t
        self.rho_b = bulk_density

    def compute_dispersion_tensor(self, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
        """Calculates anisotropic hydrodynamic dispersion tensor D(x,v)."""
        v_mag = np.sqrt(vx**2 + vy**2) + 1e-8
        # Longitudinal and transverse mechanical dispersion components
        d_xx = self.alpha_l * (vx**2 / v_mag) + self.alpha_t * (vy**2 / v_mag)
        return d_xx

    def compute_retardation_factor(self, porosity: float, concentration: np.ndarray) -> np.ndarray:
        """Computes phase partitioning retardation factor R(x) under Freundlich sorption."""
        n_freundlich = 0.85
        k_freundlich = 1.2
        # dS/dC derivative approximation for sorption isotherm
        ds_dc = k_freundlich * n_freundlich * (np.maximum(concentration, 1e-6) ** (n_freundlich - 1))
        retardation = 1.0 + (self.rho_b / porosity) * ds_dc
        return retardation

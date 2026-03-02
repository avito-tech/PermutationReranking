from dataclasses import dataclass

@dataclass
class BaseSolverConfig:
    """Base configuration shared by all solvers"""
    visibility: float = 0.97
    epsilon: float = 1e-06


@dataclass
class PermRSolverConfig(BaseSolverConfig):
    """Configuration for the PermR solver"""
    fix_probability: float = 1.0
    n_iterations: int = 1000
    random_seed: int = 42

    def __post_init__(self):
        if not 0 <= self.fix_probability <= 1:
            raise ValueError(f'Fix probability must be between 0 and 1, got {self.fix_probability}')
        if self.n_iterations <= 0:
            raise ValueError(f'Number of iterations must be positive, got {self.n_iterations}')
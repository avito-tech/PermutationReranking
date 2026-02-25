from dataclasses import dataclass

@dataclass
class BaseSolverConfig:
    """Base configuration shared by all solvers"""
    visibility: float = 0.97
    epsilon: float = 1e-06


@dataclass
class MutationSolverConfig(BaseSolverConfig):
    """Configuration specific to Mutation Controller"""
    fix_probability: float = 1.0
    n_mutations: int = 1000
    random_seed: int = 42
    
    def __post_init__(self):
        if not 0 <= self.fix_probability <= 1:
            raise ValueError(f'Fix probability must be between 0 and 1, got {self.fix_probability}')
        if self.n_mutations <= 0:
            raise ValueError(f'Number of mutations must be positive, got {self.n_mutations}')
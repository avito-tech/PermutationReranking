from abc import ABC, abstractmethod
from typing import Optional, List
from rank_optimizer.lower_bound import LowerBound
import pandas as pd
from rank_optimizer.solver_config import BaseSolverConfig

class Solver(ABC):
    _lower_bounds: List[LowerBound]
    _objective_column: str
    _initial_top: pd.DataFrame
    _top_size: int
    _visibility: float
    _epsilon: float

    def __init__(self, initial_top: pd.DataFrame, config: BaseSolverConfig):
        self._initial_top = initial_top.copy().reset_index(drop = True)
        self._top_size = len(initial_top)
        self._visibility = config.visibility
        self._epsilon = config.epsilon
        self._lower_bounds = []

    def add_lower_bound(self, lower_bound: float, column: str, top: Optional[int] = None) -> None:
        if top is None:
            top = self._top_size
        else:
            top = min(top, self._top_size)
        self._lower_bounds.append(
            LowerBound(column, lower_bound = lower_bound - self._epsilon, top = top)
        )

    def add_upper_bound(self, upper_bound: float, column: str, top: Optional[int] = None) -> None:
        if top is None:
            top = self._top_size
        else:
            top = min(top, self._top_size)
        self._lower_bounds.append(
            LowerBound(column, revert_column = True, lower_bound = - upper_bound - self._epsilon, top = top)
        )

    def set_objective(self, objective_column: str) -> None:
        self._objective_column = objective_column

    @abstractmethod
    def solve(self) -> pd.DataFrame:
        pass

    def _weight(self, top: Optional[int] = None) -> float:
        if top is None:
            top = self._top_size
        return sum(self._visibility_at_pos(j) for j in range(top))
    
    def _visibility_at_pos(self, position: int) -> float:
        return self._visibility ** position

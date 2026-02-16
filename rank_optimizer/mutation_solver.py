from __future__ import annotations

from rank_optimizer.abstract_solver import Solver
from rank_optimizer.lower_bound import LowerBound
import pandas as pd
import random
import copy
from rank_optimizer.solver_config import MutationSolverConfig

class MutationSolver(Solver):
    _idxs_for_lb_mutations: dict[LowerBound, dict[int, float]]
    _idxs_for_obj_mutations: dict[int, float]
    _best_objective: float
    _data: dict[str, list[float]]
    _data_best_permutation: dict[str, list[float]]
    _data_size: int
    _fix_probability: float
    _n_mutations: int

    def __init__(
            self, initial_top: pd.DataFrame, config: MutationSolverConfig = MutationSolverConfig()
            ):
        super().__init__(initial_top, config)
        self._data = {}
        self._idxs_for_lb_mutations = {}
        self._idxs_for_obj_mutations = {}
        self._data_best_permutation = {}
        self._best_objective = None
        self._fix_probability = config.fix_probability
        self._n_mutations = config.n_mutations
        random.seed(config.random_seed)

    def _get_current_objective(self) -> float:
        return sum(self._data[self._objective_column][i] * 0.97**i for i in range(self._top_size))
    
    def _get_best_objective(self) -> float:
        return self._best_objective
    
    def _get_metric(self, column: str, top: int | None = None) -> float:
        if top is None:
            top = self._top_size
        return sum(
            self._visibility_at_pos(i) * self._data[column][i]  for i in range(top)
            ) / self._weight(top)

    def _set_idxs_for_mutations(self, top_range: list[int]) -> None:
        for lower_bound in self._lower_bounds:
            for i in top_range:
                if i + 1 <= lower_bound.top:
                    first = self._data[lower_bound.column][i]
                    second = self._data[lower_bound.column][i + 1]
                    if second > first:
                        local_win_value = second - first
                        self._idxs_for_lb_mutations[lower_bound][i] = local_win_value

        column = self._objective_column
        for i in top_range:
            first = self._data[column][i]
            second = self._data[column][i + 1]
            if second > first:
                local_win_value = second - first
                self._idxs_for_obj_mutations[i] = local_win_value


    def _get_violation_lower_bounds(self) -> list[LowerBound]:
        return [
            lower_bound for lower_bound in self._lower_bounds 
            if self._get_metric(lower_bound.column, lower_bound.top) < lower_bound.lower_bound
        ]
                            
    def _swap_mutation(self, idx: int) -> None:
        for column in self._data:
            self._data[column][idx], self._data[column][idx + 1] = self._data[column][idx + 1], self._data[column][idx]
        
        for i in [idx - 1, idx, idx + 1]:
            for lower_bound in self._lower_bounds:
                if i in self._idxs_for_lb_mutations[lower_bound]:
                    del self._idxs_for_lb_mutations[lower_bound][i]
            if i in self._idxs_for_obj_mutations:
                del self._idxs_for_obj_mutations[i]
        range_for_mutations = [idx - 1, idx, idx + 1]
        if idx == 0:
            range_for_mutations = range_for_mutations[1:]
        if idx + 1 == self._top_size - 1:
            range_for_mutations = range_for_mutations[:-1]
        self._set_idxs_for_mutations(range_for_mutations)

    def _fix_small_top_mutation(self, fix_lower_bound: LowerBound) -> None:
        for i in range(fix_lower_bound.top):
            sorted_lb_column = sorted(self._data[fix_lower_bound.column])
            max_elem_idx = self._data[fix_lower_bound.column].index(sorted_lb_column[i])
            if max_elem_idx != i:
                for j in range(max_elem_idx - 1, i - 1, -1):
                    self._swap_mutation(j)
                break

    def _fix_violation_mutations(self) -> None:
        fix_lower_bound = random.choice(self._get_violation_lower_bounds())
        if not self._idxs_for_lb_mutations[fix_lower_bound]:
            self._fix_small_top_mutation(fix_lower_bound)
        else:
            fix_idx = random.choices(   
                list(self._idxs_for_lb_mutations[fix_lower_bound].keys()),
                weights = list(self._idxs_for_lb_mutations[fix_lower_bound].values()),
                k = 1
            )[0]
            self._swap_mutation(fix_idx)
    
    def _objective_mutation(self) -> None:
        fix_idx = random.choices(
            list(self._idxs_for_obj_mutations.keys()),
            weights = list(self._idxs_for_obj_mutations.values()),
            k = 1
        )[0]
        self._swap_mutation(fix_idx)
    
    def _is_no_violations(self) -> bool:
        for lower_bound in self._lower_bounds:
            if self._get_metric(lower_bound.column, lower_bound.top) < lower_bound.lower_bound:
                return False
        return True

    def _fill_data(self) -> None:
        self._data['pos'] = list(self._initial_top['pos'])
        self._data[self._objective_column] = list(self._initial_top[self._objective_column].astype(float).fillna(0))
        for lb in self._lower_bounds:
            if lb.revert_column:
                self._data[lb.column] = list(-1 * self._initial_top[lb.column].astype(float).fillna(0))
            else:
                self._data[lb.column] = list(self._initial_top[lb.column].astype(float).fillna(0))
        self._data_size = len(self._initial_top)

    def _prepare_for_mutations(self) -> None:
        for lb in self._lower_bounds:
            self._idxs_for_lb_mutations[lb] = {}
        self._set_idxs_for_mutations(range(self._top_size - 1))
        self._best_objective = self._get_current_objective()
        self._data_best_permutation = copy.deepcopy(self._data)

    def _do_mutations(self, fix_probability: float, n_mutations: int) -> None:
        for _ in range(n_mutations):
            if (random.random() < fix_probability or not self._idxs_for_obj_mutations) and not self._is_no_violations():
                self._fix_violation_mutations()
            elif self._idxs_for_obj_mutations:
                self._objective_mutation()
            else:
                return
            if self._get_current_objective() > self._best_objective and self._is_no_violations():
                self._best_objective = self._get_current_objective()
                self._data_best_permutation = copy.deepcopy(self._data)

    def _get_resulting_top(self) -> pd.DataFrame:
        resulting_order = self._data_best_permutation['pos']
        new_df = self._initial_top.iloc[resulting_order]
        new_df.reset_index(inplace = True, drop = True)
        new_df['pos'] = new_df.index
        return new_df
    
    def _violated_column(self) -> str | None:
        for lower_bound in self._lower_bounds:
            if self._get_metric(lower_bound.column, lower_bound.top) < lower_bound.lower_bound:
                return lower_bound.column
        return None
    
    def solve(self) -> pd.DataFrame:
        self._fill_data()
        if (violated_column := self._violated_column()) is not None:
            raise ValueError(f'Initial solution is not feasible. Violation in {violated_column}')
        self._prepare_for_mutations()
        self._do_mutations(self._fix_probability, self._n_mutations)
        return self._get_resulting_top()

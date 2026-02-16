from dataclasses import dataclass

@dataclass(frozen=True)
class LowerBound():
    column: str
    lower_bound: float
    top: int
    revert_column: bool = False

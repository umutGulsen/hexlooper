from dataclasses import dataclass


@dataclass(frozen=True)
class Hex:
    ix: int
    r: float
    center_x: float
    center_y: float
    axial: tuple[int, int]

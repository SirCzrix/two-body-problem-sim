from abc import ABC, abstractmethod

import numpy as np

from src import constants as const


class ForceModel(ABC):
    @abstractmethod
    def calc_acceleration(self, t: float, state: np.ndarray) -> np.ndarray:
        pass

    def calc_derivative(self, t: float, state: np.ndarray) -> np.ndarray:
        return np.concatenate((state[3:6], self.calc_acceleration(t, state)))


class CentralGravity(ForceModel):
    def __init__(self, mu: float = const.EARTH_MU) -> None:
        self.mu = mu

    def calc_acceleration(self, t: float, state: np.ndarray) -> np.ndarray:
        r_val_cube = np.linalg.norm(state[0:3]) ** 3
        a_vector = -(self.mu / r_val_cube) * (state[0:3])  # G*M/r^3 *-r_vector
        return a_vector


class ZonalHarmonicsPerturbation(ForceModel):
    """Only J2,J3,J4 perturbations included"""

    def __init__(self, n: int = 4, j_val_arr: np.ndarray | None = None) -> None:
        if n < 2 or n > 4:
            raise ValueError(f"Value of n expected in range [2,4], given value {n}")
        if j_val_arr is None:
            j_val_arr = np.array([const.EARTH_J2, const.EARTH_J3, const.EARTH_J4])
            j_val_arr = j_val_arr[: n - 1]
        if j_val_arr.shape != (n - 1,):
            raise ValueError(
                f"Expected array size of ({n - 1},), given array size {j_val_arr.shape}"
            )
        self.n = n
        self.j_val_arr = np.array(j_val_arr, dtype=float, copy=True)

    def calc_acceleration(self, t: float, state: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(state[0:3])
        zr_square = (state[2] / r) ** 2  # z^2/r^2

        j2_vec = np.zeros((3,))
        j2_vec[0:2] = state[0:2] * (1 - 5 * zr_square)
        j2_vec[2] = state[2] * (3 - 5 * zr_square)
        j2_factor = (
            -(3 / 2)
            * self.j_val_arr[0]
            * const.EARTH_MU
            * (const.EARTH_RADIUS_E**2)
            / (r**5)
        )
        j2_vec *= j2_factor
        a_vec = j2_vec
        if self.n > 2:
            j3_vec = np.zeros((3,))
            j3_vec[0:2] = (state[0:2] * state[2]) * (3 - 7 * zr_square)
            j3_vec[2] = (state[2] ** 2) * (6 - 7 * zr_square) - (3 / 5) * r**2
            j3_factor = (
                -(5 / 2)
                * self.j_val_arr[1]
                * const.EARTH_MU
                * (const.EARTH_RADIUS_E**3)
                / (r**7)
            )
            j3_vec *= j3_factor
            a_vec += j3_vec
        if self.n > 3:
            zr_4 = zr_square**2  # z^4/r^4
            j4_vec = np.zeros((3,))
            j4_vec[0:2] = state[0:2] * (1 - 14 * zr_square + 21 * zr_4)
            j4_vec[2] = state[2] * (5 - 70 / 3 * zr_square + 21 * zr_4)
            j4_factor = (
                (15 / 8)
                * self.j_val_arr[2]
                * const.EARTH_MU
                * (const.EARTH_RADIUS_E**4)
                / (r**7)
            )
            j4_vec *= j4_factor
            a_vec += j4_vec
        return a_vec


class CompositeForceModel(ForceModel):
    def __init__(self, models: list[ForceModel]) -> None:
        if not models:
            raise ValueError("Didn't attach any force model")
        self.models = list(models)

    def calc_acceleration(self, t: float, state: np.ndarray) -> np.ndarray:
        return sum(
            (model.calc_acceleration(t, state) for model in self.models),
            start=np.zeros((3,)),
        )

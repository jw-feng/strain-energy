"""Tests for _FlatBottomRestraint's energy/force math in backends.py.

No ase/GPU deps needed: `atoms` only needs a .get_positions() method for
adjust_forces/adjust_potential_energy, so we use a tiny stub.

Run: pytest -q (in the strain_energy conda env).
"""
import numpy as np
import pytest

from strain_energy.backends import _FlatBottomRestraint, _EV_TO_KCAL


class _StubAtoms:
    def __init__(self, positions):
        self._pos = np.array(positions, dtype=float)

    def get_positions(self):
        return self._pos


def test_inside_width_zero_energy_and_no_force_change():
    ref_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    restraint = _FlatBottomRestraint([(0, 1.0, 5.0)], ref_pos)
    # atom 0 sits exactly at its reference -> d=0 <= w=1.0
    atoms = _StubAtoms(ref_pos)
    assert restraint.adjust_potential_energy(atoms) == pytest.approx(0.0)
    forces = np.zeros_like(ref_pos)
    restraint.adjust_forces(atoms, forces)
    np.testing.assert_array_equal(forces, np.zeros_like(ref_pos))


def test_outside_width_energy_and_force_match_formula():
    ref_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    w, k = 1.0, 5.0
    restraint = _FlatBottomRestraint([(0, w, k)], ref_pos)
    # move atom 0 to (3, 0, 0) -> d = 3.0, outside w=1.0
    pos = ref_pos.copy()
    pos[0] = [3.0, 0.0, 0.0]
    atoms = _StubAtoms(pos)

    d = 3.0
    k_ev = k / _EV_TO_KCAL
    expected_e = 0.5 * k_ev * (d - w) ** 2
    assert restraint.adjust_potential_energy(atoms) == pytest.approx(expected_e)

    forces = np.zeros_like(pos)
    restraint.adjust_forces(atoms, forces)
    d_vec = pos[0] - ref_pos[0]
    expected_f0 = -k_ev * (d - w) * (d_vec / d)
    np.testing.assert_allclose(forces[0], expected_f0)
    np.testing.assert_array_equal(forces[1], [0.0, 0.0, 0.0])  # untouched atom


def test_only_listed_atoms_are_touched():
    ref_pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    restraint = _FlatBottomRestraint([(1, 0.5, 5.0)], ref_pos)
    pos = ref_pos.copy()
    pos[0] = [10.0, 0.0, 0.0]  # atom 0 moved far but NOT restrained
    pos[1] = [2.0, 0.0, 0.0]   # atom 1 moved and IS restrained
    atoms = _StubAtoms(pos)
    forces = np.zeros_like(pos)
    restraint.adjust_forces(atoms, forces)
    np.testing.assert_array_equal(forces[0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(forces[2], [0.0, 0.0, 0.0])
    assert not np.allclose(forces[1], [0.0, 0.0, 0.0])


def test_multiple_restraints_sum_independently():
    ref_pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    restraint = _FlatBottomRestraint([(0, 0.5, 5.0), (1, 0.5, 10.0)], ref_pos)
    pos = np.array([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    atoms = _StubAtoms(pos)
    e = restraint.adjust_potential_energy(atoms)
    k0_ev = 5.0 / _EV_TO_KCAL
    k1_ev = 10.0 / _EV_TO_KCAL
    expected = 0.5 * k0_ev * (2.0 - 0.5) ** 2 + 0.5 * k1_ev * (3.0 - 0.5) ** 2
    assert e == pytest.approx(expected)


def test_force_matches_finite_difference_gradient_outside_width():
    ref_pos = np.array([[0.0, 0.0, 0.0]])
    w, k = 0.3, 8.0
    restraint = _FlatBottomRestraint([(0, w, k)], ref_pos)

    def energy_at(pos):
        return restraint.adjust_potential_energy(_StubAtoms(pos))

    base = np.array([[1.2, 0.4, -0.3]])  # outside width
    forces = np.zeros_like(base)
    restraint.adjust_forces(_StubAtoms(base), forces)

    h = 1e-6
    numeric = np.zeros_like(base)
    for dim in range(3):
        plus = base.copy(); plus[0, dim] += h
        minus = base.copy(); minus[0, dim] -= h
        numeric[0, dim] = -(energy_at(plus) - energy_at(minus)) / (2 * h)

    np.testing.assert_allclose(forces, numeric, atol=1e-4)

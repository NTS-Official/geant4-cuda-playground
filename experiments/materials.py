"""Offline Compton and photoelectric attenuation for the three phantom materials."""

# Model and tabulated coefficients from the Geant4 Collaboration; see
# Geant4/LICENSE and docs/materials.md for the license and source locations.

import numpy as np

__all__ = ['MATERIALS', 'cross_sections']

_AVOGADRO_PER_MOL = 6.02214076e23
_ELECTRON_REST_ENERGY_KEV = 510.998910
_BARN_CM2 = 1.0e-24
_ATOMIC_MASS_UNIT_G = 931.494028e6 * 1.602176634e-19 * 1.0e3 / 299792458.0**2

# (Z, natural molar mass in g/mol, Sandia Z/A, Sandia rows).
# Each row is (left boundary in keV, a1, a2, a3, a4), with aj in cm² keV^j/g.
# Keep the row covering 10 keV and all following rows through 511 keV.
_ELEMENTS = {
    'H': (1, 1.00794075266514, 0.9921, (
        (4.0, 0.00118, -0.08236, 2.886, 5.534),
        (20.0, 1.62e-05, -0.00561, 1.214, 17.61),
        (100.0, 1.034e-06, -0.0004114, 0.6287, 39.27),
        (500.0, 4.599e-07, 0.0005006, -0.01425, 196.0),
    )),
    'C': (6, 12.01073638, 0.4995, (
        (4.0, 1.64, -94.28, 2872.0, -558.3),
        (20.0, -0.003742, -1.232, 948.9, 14060.0),
        (100.0, 0.000676, -0.1164, 656.6, 27390.0),
        (500.0, 0.0004503, 0.4692, 218.3, 130800.0),
    )),
    'N': (7, 14.00676896, 0.4998, (
        (4.0, 2.019, -124.9, 4609.0, -942.1),
        (20.0, 0.01709, -8.196, 2345.0, 13690.0),
        (100.0, 0.001872, -0.6732, 1282.0, 57000.0),
        (500.0, 0.0008122, 0.8364, 441.0, 235800.0),
    )),
    'O': (8, 15.999390411, 0.5000, (
        (4.0, 2.745, -174.7, 7159.0, -2213.0),
        (20.0, 0.03774, -15.59, 4045.0, 18100.0),
        (100.0, 0.003169, -1.146, 2194.0, 91310.0),
        (500.0, 0.001367, 1.473, 721.4, 404800.0),
    )),
    'Na': (11, 22.9898, 0.4785, (
        (1.073, 1.732, -185.3, 17120.0, -8415.0),
        (20.0, 0.2726, -82.18, 14750.0, 9467.0),
        (100.0, 0.002083, 4.548, 5521.0, 335800.0),
        (500.0, 0.004199, 4.808, 1793.0, 1898000.0),
    )),
    'Mg': (12, 24.30501576, 0.4937, (
        (1.305, -0.6648, -108.4, 22190.0, -12410.0),
        (20.0, 0.408, -120.5, 21390.0, -114.3),
        (100.0, 0.008338, 2.236, 8819.0, 428400.0),
        (500.0, 0.006233, 7.344, 2662.0, 2460000.0),
    )),
    'P': (15, 30.9738, 0.4843, (
        (2.144, -6.098, 77.12, 41960.0, -34370.0),
        (20.0, 0.571, -200.1, 45050.0, -38530.0),
        (100.0, 0.03613, -8.426, 22770.0, 808000.0),
        (500.0, 0.01421, 17.7, 6221.0, 5554000.0),
    )),
    'S': (16, 32.06611426, 0.4991, (
        (2.472, -10.21, 234.6, 51640.0, -47070.0),
        (20.0, 0.7467, -253.4, 58000.0, -66910.0),
        (100.0, 0.06338, -34.43, 40580.0, 223300.0),
        (500.0, 0.01857, 23.98, 6706.0, 8358000.0),
    )),
    'Cl': (17, 35.4525734, 0.4795, (
        (2.824, -11.92, 325.3, 59270.0, -59800.0),
        (20.0, 0.8789, -292.0, 68600.0, -101800.0),
        (100.0, 0.06556, -21.75, 38950.0, 973700.0),
        (500.0, 0.02236, 28.84, 9717.0, 9001000.0),
    )),
    'K': (19, 39.0982931613, 0.4860, (
        (3.607, -21.13, 716.1, 81830.0, -98590.0),
        (20.0, 1.048, -364.4, 98440.0, -176000.0),
        (100.0, 0.104, -35.53, 60960.0, 1226000.0),
        (500.0, 0.03453, 46.21, 16690.0, 12380000.0),
    )),
    'Ca': (20, 40.078031641, 0.4990, (
        (4.037, -30.15, 1141.0, 94590.0, -119500.0),
        (20.0, 1.408, -455.3, 120600.0, -253100.0),
        (100.0, 0.1204, -53.56, 87790.0, 625200.0),
        (500.0, 0.04178, 57.61, 13770.0, 20190000.0),
    )),
}

_water_molar_mass_g_mol = 2 * _ELEMENTS['H'][1] + _ELEMENTS['O'][1]
MATERIALS = [
    dict(name='water', density=1.0, fractions={
        'H': 2 * _ELEMENTS['H'][1] / _water_molar_mass_g_mol,
        'O': _ELEMENTS['O'][1] / _water_molar_mass_g_mol,
    }),
    dict(name='lung', density=0.26, fractions={
        'H': 0.105, 'C': 0.083, 'N': 0.023, 'O': 0.779, 'Na': 0.002,
        'P': 0.001, 'S': 0.002, 'Cl': 0.003, 'K': 0.002,
    }),
    dict(name='cortical_bone', density=1.92, fractions={
        'H': 0.034, 'C': 0.155, 'N': 0.042, 'O': 0.435, 'Na': 0.001,
        'Mg': 0.002, 'P': 0.103, 'S': 0.003, 'Ca': 0.225,
    }),
]

# Rows are the d, e, f coefficients of G4KleinNishinaCompton, in barn.
_COMPTON_D = np.array([0.27965, -0.18300, 6.7527, -19.798], dtype=np.float64)
_COMPTON_E = np.array([1.9756e-5, -1.0205e-2, -7.3913e-2, 2.7079e-2], dtype=np.float64)
_COMPTON_F = np.array([-3.9178e-7, 6.8241e-5, 6.0480e-5, 3.0274e-4], dtype=np.float64)


def _klein_nishina_fit_barn(z, energy_keV):
    p1, p2, p3, p4 = z * (_COMPTON_D + z * (_COMPTON_E + z * _COMPTON_F))
    x = energy_keV / _ELECTRON_REST_ENERGY_KEV
    return p1 * np.log1p(2 * x) / x + (p2 + x * (p3 + p4 * x)) / (1 + x * (20 + x * (230 + 440 * x)))


def _compton_cm2_per_atom(z, energy_keV):
    t0_keV = 40.0 if z == 1 else 15.0
    sigma_t0_barn = _klein_nishina_fit_barn(z, t0_keV)
    sigma_next_barn = _klein_nishina_fit_barn(z, t0_keV + 1.0)
    c1 = -t0_keV * (sigma_next_barn - sigma_t0_barn) / sigma_t0_barn
    c2 = 0.150 if z == 1 else 0.375 - 0.0556 * np.log(z)
    sigma_barn = _klein_nishina_fit_barn(z, np.maximum(energy_keV, t0_keV))
    below = energy_keV < t0_keV
    y = np.log(energy_keV[below] / t0_keV)
    sigma_barn[below] *= np.exp(-y * (c1 + c2 * y))
    return sigma_barn * _BARN_CM2


def _sandia_cm2_per_atom(z, z_to_a, rows, energy_keV):
    sandia = np.asarray(rows, dtype=np.float64)
    interval = np.searchsorted(sandia[:, 0], energy_keV, side='right') - 1
    a1, a2, a3, a4 = sandia[interval, 1:].T
    inv_energy = 1.0 / energy_keV
    mass_attenuation_cm2_g = inv_energy * (a1 + inv_energy * (a2 + inv_energy * (a3 + inv_energy * a4)))
    # Keep Geant4's Sandia reference mass instead of substituting the NIST molar mass.
    return (z * _ATOMIC_MASS_UNIT_G / z_to_a) * mass_attenuation_cm2_g


def cross_sections() -> np.ndarray:
    """Return a fresh C-contiguous float64 array of attenuation in cm⁻¹.

    Indices are [integer energy in keV minus 10, material, process]; rows
    cover 10–511 keV, materials follow MATERIALS, and processes are Compton
    then photoelectric. This function evaluates the fits without file I/O.
    """
    energy_keV = np.arange(10, 512, dtype=np.float64)
    table = np.zeros((energy_keV.size, len(MATERIALS), 2), dtype=np.float64, order='C')
    for index, material in enumerate(MATERIALS):
        for symbol, fraction in material['fractions'].items():
            z, molar_mass_g_mol, z_to_a, rows = _ELEMENTS[symbol]
            atoms_per_cm3 = material['density'] * fraction * _AVOGADRO_PER_MOL / molar_mass_g_mol
            table[:, index, 0] += atoms_per_cm3 * _compton_cm2_per_atom(z, energy_keV)
            table[:, index, 1] += atoms_per_cm3 * _sandia_cm2_per_atom(z, z_to_a, rows, energy_keV)
    return table

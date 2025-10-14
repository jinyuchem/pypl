import numpy as np
from math import factorial, sqrt, pi
import xml.etree.ElementTree as ET
import h5py
import yaml


ry2ev = 13.605693122994017
bohr2ang = 0.529177210903


def parse_atoms_qexml(fileName):
    """
    Parse atomic structure information from a Quantum ESPRESSO XML output file.

    Parameters
    ----------
    fileName : str
        Path to the QE XML file.

    Returns
    -------
    atomic_symbols : list of str
        Atomic symbols for all atoms in the structure.
    atomic_positions : ndarray of shape (N, 3)
        Cartesian atomic coordinates in Ångström.
    cell_parameters : ndarray of shape (3, 3)
        Lattice vectors (cell parameters) in Ångström.
    """

    tree = ET.parse(fileName)
    root = tree.getroot()

    atomic_structure = root.find("output/atomic_structure")

    atomic_symbols = []
    atomic_positions = []

    for atom in atomic_structure.find("atomic_positions").findall("atom"):
        name = atom.attrib["name"]
        coords = list(map(float, atom.text.strip().split()))
        atomic_symbols.append(name)
        atomic_positions.append(coords)
    atomic_positions = np.array(atomic_positions, dtype=np.float64) * bohr2ang

    cell_parameters = []
    for i in [1, 2, 3]:
        a = atomic_structure.find(f"cell/a{i}").text.split()
        cell_parameters.append(a)
    cell_parameters = np.array(cell_parameters, dtype=np.float64) * bohr2ang

    return atomic_symbols, atomic_positions, cell_parameters


def parse_forces_qexml(fileName):
    """
    Parse atomic forces from a Quantum ESPRESSO XML output file.

    Parameters
    ----------
    fileName : str
        Path to the QE XML file.

    Returns
    -------
    atomic_symbols : list of str
        Atomic symbols for all atoms in the structure.
    forces : ndarray of shape (N, 3)
        Forces on atoms in eV/Å.

    Raises
    ------
    ValueError
        If the `<forces>` tag cannot be found in the XML file.
    """

    tree = ET.parse(fileName)
    root = tree.getroot()

    atomic_structure = root.find("output/atomic_structure")

    atomic_symbols = []
    for atom in atomic_structure.find("atomic_positions").findall("atom"):
        name = atom.attrib["name"]
        atomic_symbols.append(name)

    forces_tag = root.find("output/forces")
    if forces_tag is None:
        raise ValueError("Could not find <forces> tag in <output>.")

    force_values = np.fromstring(forces_tag.text, sep=" ", dtype=np.float64)
    forces = force_values.reshape((-1, 3)) * 2.0 * ry2ev / bohr2ang

    return atomic_symbols, forces


def parse_total_energy_qexml(fileName):
    """
    Parse the final total energy from a Quantum ESPRESSO XML output file.

    Parameters
    ----------
    fileName : str
        Path to the QE XML file.

    Returns
    -------
    total_energy : float
        Total energy in eV.

    Raises
    ------
    ValueError
        If the `<total_energy/etot>` tag cannot be found in the XML file.
    """

    tree = ET.parse(fileName)
    root = tree.getroot()

    energy_tag = root.find("output/total_energy/etot")
    if energy_tag is None:
        raise ValueError("Could not find <total_energy/etot> tag in <output>.")

    total_energy = float(energy_tag.text) * 2.0 * ry2ev

    return total_energy


def parse_phonopy_h5(fileName, real_tol=1e-10):
    """
    Parse phonon frequencies and eigenmodes from a Phonopy HDF5 file.

    Parameters
    ----------
    fileName : str
        Path to the Phonopy HDF5 file (e.g., ``phonon.hdf5``).
    real_tol : float, optional
        Tolerance below which imaginary components of eigenmodes are discarded.
        Default is ``1e-10``.

    Returns
    -------
    freqs : ndarray of shape (M,)
        Phonon frequencies in THz.
    modes : ndarray of shape (M, Nat, 3)
        Phonon eigenmodes. Converted to real if imaginary parts are negligible.

    Raises
    ------
    ValueError
        If the imaginary part of eigenmodes exceeds ``real_tol``.
    """

    with h5py.File(fileName, "r") as f:
        freqs = np.array(list(f.values())[1][0], dtype=np.float64)
        modes = np.array(list(f.values())[0][0])

    modes = np.swapaxes(modes, 0, 1)
    modes = modes.reshape(freqs.shape[0], -1, 3)

    max_imag = np.max(np.abs(modes.imag))
    if max_imag > real_tol:
        raise ValueError(f"Imaginary part of eigenmodes exceeds tolerance: max |Im| = {max_imag:.2e}")

    modes = modes.real
    return freqs, modes


def parse_phonopy_yaml(fileName="band.yaml", real_tol=1e-10):
    """
    Parse phonon frequencies and eigenmodes from a Phonopy ``band.yaml`` file.

    Parameters
    ----------
    fileName : str, optional
        Path to the ``band.yaml`` file. Default is ``"band.yaml"``.
    real_tol : float, optional
        Tolerance for discarding imaginary parts of eigenmodes.
        Default is ``1e-10``.

    Returns
    -------
    freqs : ndarray of shape (3N,)
        Phonon frequencies in THz.
    modes : ndarray of shape (3N, N, 3)
        Phonon eigenmodes.

    Raises
    ------
    ValueError
        If the imaginary component of any eigenvector exceeds ``real_tol``.
    """

    with open(fileName, "r") as f:
        data = yaml.safe_load(f)

    bands = data["phonon"][0]["band"]
    num_modes = len(bands)
    num_atoms = len(bands[0]["eigenvector"])

    freqs = np.zeros(num_modes)
    modes = np.zeros((num_modes, num_atoms, 3))

    for i, band in enumerate(bands):
        # Frequency in THz
        freq_thz = band["frequency"]
        freqs[i] = float(freq_thz)

        for a, atom_vec in enumerate(band["eigenvector"]):
            for d in range(3):
                real, imag = atom_vec[d]
                if abs(imag) > real_tol:
                    raise ValueError(
                        f"Imaginary part too large at mode {i}, atom {a}, direction {d}: "
                        f"|Im| = {imag:.2e} > {real_tol:.1e}"
                    )
                modes[i, a, d] = float(real)

    return freqs, modes


try:
    from scipy.special import eval_hermite
    _HERMITE = eval_hermite
except Exception:
    def _HERMITE(n, y):
        """Fallback implementation of physicists' Hermite polynomial H_n(y)."""
        y = np.asarray(y)
        if n == 0:
            return np.ones_like(y)
        if n == 1:
            return 2.0 * y
        Hm2 = np.ones_like(y)      # H_0
        Hm1 = 2.0 * y              # H_1
        for k in range(1, n):
            H = 2.0 * y * Hm1 - 2.0 * k * Hm2
            Hm2, Hm1 = Hm1, H
        return Hm1


def sho_state(n: int, x: np.ndarray, m: float = 1.0, w: float = 1.0, hbar: float = 1.0):
    """
    Compute the normalized eigenstate of the 1D quantum harmonic oscillator.

    Parameters
    ----------
    n : int
        Quantum number (n >= 0).
    x : array_like
        Real-space grid points.
    m : float, optional
        Mass (default is 1.0).
    w : float, optional
        Angular frequency (default is 1.0).
    hbar : float, optional
        Reduced Planck constant (default is 1.0).

    Returns
    -------
    E_n : float
        Energy eigenvalue, :math:`E_n = \hbar \omega (n + 1/2)`.
    psi_n : ndarray of shape (len(x),)
        Normalized wavefunction values :math:`\psi_n(x)` on the grid `x`.
    """
    x = np.asarray(x, dtype=float)
    assert n >= 0 and int(n) == n, "n must be a nonnegative integer"

    # Energy
    E_n = hbar * w * (n + 0.5)

    # Useful constants
    alpha = m * w / hbar                    # (length)^{-2}
    y = np.sqrt(alpha) * x                  # dimensionless coordinate

    # Normalization: (alpha/pi)^(1/4) / sqrt(2^n n!)
    prefac = (alpha / pi) ** 0.25 / sqrt(2.0**n * factorial(n))

    # Wavefunction
    psi_n = prefac * np.exp(-0.5 * y**2) * _HERMITE(n, y)
    return E_n, psi_n


def sho_spectrum(N: int, x: np.ndarray, m: float = 1.0, w: float = 1.0, hbar: float = 1.0):
    """
    Compute the first N energy levels and eigenfunctions of the 1D harmonic oscillator.

    Parameters
    ----------
    N : int
        Number of states to compute.
    x : ndarray
        Real-space grid points.
    m : float, optional
        Mass (default is 1.0).
    w : float, optional
        Angular frequency (default is 1.0).
    hbar : float, optional
        Reduced Planck constant (default is 1.0).

    Returns
    -------
    E : ndarray of shape (N,)
        Energies of the first N eigenstates.
    Psi : ndarray of shape (len(x), N)
        Wavefunctions, where column k corresponds to ψ_k(x).
    """
    E = np.empty(N)
    Psi = np.empty((len(x), N))
    for n in range(N):
        E[n], Psi[:, n] = sho_state(n, x, m=m, w=w, hbar=hbar)
    return E, Psi

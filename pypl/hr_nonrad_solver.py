import numpy as np
from scipy import constants
from .utils import *
from .hr_factors import hr_factors
from .lineshape import lineshape
from .hr_solver import hr_solver

class hr_nonrad_solver(hr_solver):
    """
    High-level solver for computing nonradiative rate.
    """

    def __init__(self):
        return

    def compute_dH_dq(
        self,
        phonon_freqs_in,
        phonon_modes_in,
        atomic_symbols,
        nac_in,
        de_in,
        hrf_dict,
        mass_list=None,
    ):
        """
        Compute :math: `\langle I | \frac{\partial He}{\partial q} | F \rangle` matrix elements.

        Parameters
        ----------
        phonon_freqs_in : ndarray of shape (M,)
            Phonon frequencies in THz.
        phonon_modes_in : ndarray of shape (M, 3N)
            Phonon eigenmodes in Cartesian representation.
        atomic_symbols : list of str
            Atomic symbols for all atoms.
        nac_in : ndarray of shape (N, 3)
            Nonadiabatic coupling matrix in 1/Å.
        de_in : float
            Energy difference in eV.
        hrf_dict : dict
            Dictionary containing:
            - ``'freqs'`` : ndarray of phonon frequencies (rad/s).
            - ``'hr_factors'`` : ndarray of partial Huang-Rhys factors.
        mass_list : dict, optional
            Dictionary mapping element symbols to atomic masses (in a.u.).

        Returns
        -------
        dict
            Dictionary with keys:
            - ``'freqs'`` : ndarray of shape (M,), phonon frequencies in rad/s.
            - ``'hr_factors'`` : ndarray of shape (M,), Huang-Rhys factors :math:`S_k`.
        """

        print("Computing electron-phonon matrix element using nonadiabatic coupling matrix.")
        print()

        freqs = phonon_freqs_in * 1e12 * 2 * np.pi
        modes = phonon_modes_in.copy()

        # eV / \AA to J / m
        nac = nac_in / 1e-10
        de = de_in * constants.eV

        hrf = hr_factors(freqs, modes, atomic_symbols, mass_list)
        hrf.compute_dH_dq(nac, de)

        print("Norm of electron-phonon matrix element is % .12e (J/kg^{1/2}/m)" % (np.linalg.norm(hrf.dH_dq)))
        print("Norm of electron-phonon matrix element is % .12e (eV/amu^{1/2}/\AA)" % (
            np.linalg.norm(hrf.dH_dq) * constants.physical_constants['atomic mass constant'][0]**0.5 * 1e-10 / constants.eV))
        print()

        hrf_dict['dH_dq'] = hrf.dH_dq

        return hrf_dict

    def compute_dH_dq_spectral_density(self, hrf_dict, energy_axis=None, sigma=[6.0, 1.5]):
        r"""
        Compute the electron-phonon matrix element spectral density with Gaussian broadening.

        .. math::

            B(E) =
            \sum_k \frac{\hbar}{2\omega_k} |M_k|^2 [S_k G(E; 0, \hbar\sigma(\omega_k)) + (1 - 2 S_k) G(E; \hbar\omega_k, \hbar\sigma(\omega_k)) + S_k G(E; 2 \hbar\omega_k, \hbar\sigma(\omega_k))]

        where :math:`M_k` is the electron-phonon matrix element,
        :math:`S_k` is the partial Huang–Rhys factor,
        :math:`G` is a normalized Gaussian.

        Parameters
        ----------
        hrf_dict : dict
            Dictionary containing:
            - ``'freqs'`` : ndarray of phonon frequencies (rad/s).
            - ``'hr_factors'`` : ndarray of partial Huang-Rhys factors.
            - ``'dH_dq'`` : ndarray of electron-phonon matrix elements.
        energy_axis : ndarray of shape (N,), optional
            Energy axis in meV over which to evaluate the spectral density.
            If None, defaults to ``np.linspace(0, 200, 2001)``.
        sigma : list of float, optional
            Linewidth interpolation values ``[sigma_0, sigma_1]`` in meV.

        Returns
        -------
        energy_axis : ndarray of shape (N,)
            Energy axis in meV.
        spectral_density : ndarray of shape (N,)
            Spectral density :math:`B(\hbar\omega)` in 1/meV.
        """

        if energy_axis is None:
            energy_axis = np.linspace(0, 200, 2001)

        nom = hrf_dict["freqs"].shape[0]

        gfxns_0 = np.zeros((nom, energy_axis.shape[0]))
        gfxns_1 = np.zeros((nom, energy_axis.shape[0]))
        gfxns_2 = np.zeros((nom, energy_axis.shape[0]))

        collect_sigmas = self.f_sigma(hrf_dict["freqs"], sigma)

        gfxns_0[:, :] = self.gaussian(energy_axis[None, :], 0.0, collect_sigmas[:, None])

        gfxns_1[:, :] = self.gaussian(
            energy_axis[None, :],
            hrf_dict["freqs"][:, None] * constants.hbar / constants.eV * 1000,
            collect_sigmas[:, None],
        )

        gfxns_2[:, :] = self.gaussian(
            energy_axis[None, :],
            2 * hrf_dict["freqs"][:, None] * constants.hbar / constants.eV * 1000,
            collect_sigmas[:, None],
        )

        spectral_density = (
            np.dot(hrf_dict["dH_dq"]**2 * hrf_dict["hr_factors"] * constants.hbar / (2 * hrf_dict["freqs"]), gfxns_0)
            + np.dot(hrf_dict["dH_dq"]**2 * (1 - 2 * hrf_dict["hr_factors"]) * constants.hbar / (2 * hrf_dict["freqs"]), gfxns_1)
            + np.dot(hrf_dict["dH_dq"]**2 * hrf_dict["hr_factors"] * constants.hbar / (2 * hrf_dict["freqs"]), gfxns_2)
        )
        # NOTE: unit conversion: from J^2 * meV^-1 to meV
        spectral_density *= (1 / constants.eV / 1e-3)**2
        return energy_axis, spectral_density

    def compute_nonrad_lineshape_fft(
        self,
        hrf_dict,
        temp=4,
        sigma=[6, 1.5],
        zpl_broadening=0.3,
        lineshape_energy_range=[-1000, 1000],
        lineshape_energy_resolution=2001,
    ):
        r"""
        Compute the temperature-dependent optical lineshape
        using FFT of the time-domain correlation function.

        .. math::

            A(\hbar\omega, T) =
            \frac{1}{2\pi\hbar} \int dt \,
            \exp\!\left(i \omega t - \frac{|t|\gamma_\mathrm{ZPL}}{\hbar}\right) G(t, T)

        Parameters
        ----------
        hrf_dict : dict
            Dictionary containing phonon frequencies and HR factors.
        temp : float, optional
            Temperature in Kelvin. Default is 4.
        sigma : list of float, optional
            Linewidth interpolation values ``[sigma_min, sigma_max]`` in meV.
        zpl_broadening : float, optional
            Lorentzian broadening of the ZPL in meV. Default is 0.3.
        lineshape_energy_range : list of float, optional
            Symmetric energy range ``[start, end]`` in meV (must satisfy start = -end).
            Default is [-1000, 1000].
        lineshape_energy_resolution : int, optional
            Number of energy points. Default is 2001.

        Returns
        -------
        tuple
            ``(energy_axis, A(E))``, where:
            - ``energy_axis`` : ndarray of energies in meV.
            - ``A(E)`` : ndarray of the computed lineshape.

        Raises
        ------
        ValueError
            If ``lineshape_energy_range`` is not symmetric about zero.
        """

        if abs(lineshape_energy_range[0] + lineshape_energy_range[1]) > 1e-8:
            raise ValueError("Energy range must be symmetric around zero: expected start = -end.")

        energy_axis = np.linspace(
            lineshape_energy_range[0],
            lineshape_energy_range[1],
            lineshape_energy_resolution,
        )

        _lineshape = lineshape(hrf_dict)
        _lineshape.compute_nonrad_lineshape_fft(
            temp=temp,
            sigma=sigma,
            zpl_broadening=zpl_broadening,
            energy_axis=energy_axis,
        )
        self.lineshape = _lineshape.lineshape
        return self.lineshape

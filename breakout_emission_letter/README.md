# Breakout Emissions Letter

Code and data for Figures 3 and 5 of "Vera Rubin will measure flares from black hole remnants and support GW-flare associations" by K. R. Doney, S. S. Kimura and A. K. H. Kong.

## Figures

**Figure 3.** Posterior distributions of $\theta_{JN}$ for the 19 events, shaded by the fraction of the face-on brightness that reaches Earth.

    python plot_theta_jn.py

writes `figures/inclination_per_gw_event.pdf`.

**Figure 5.** Absolute and apparent AB magnitude at 600 nm of the breakout emission against remnant mass, as posterior medians for $f_\mathrm{op} = 0.1$, with the pair 1 host AGN and the ZTF and Rubin 30 s depths.

    python plot_magnitude_mass.py

writes `figures/magnitude_mass_distance_t24_hostline.pdf`.

Both scripts also save a PNG copy. They need NumPy, SciPy and Matplotlib (`pip install -r requirements.txt`) and were run with Python 3.11, NumPy 2.3, SciPy 1.17 and Matplotlib 3.10.

## Contents

- `breakout_model.py`: The breakout model of Section 4.2, which follows Tagawa et al. (2024) in the disc of their pair 1. It gives the gas capture rate, jet power and jet head speed of each remnant, the viewing-angle weight of Equation (3) and the AB magnitude of Equation (4).
- `plot_theta_jn.py` and `plot_magnitude_mass.py`: The plotting scripts.
- `data/posteriors/`: Posterior samples of the 19 events whose source-frame primary mass is at least 50 solar masses at the lower end of its 90% credible interval.
- `data/reference/`: The same for GW150914, shown as the reference event in Figure 5.
- `figures/`: The figures as produced by the scripts.

Each `.npz` file holds the samples of `theta_jn`, `iota`, `final_mass_source`, `final_spin`, `mass_1_source`, `luminosity_distance` and `redshift`, and a JSON `meta` entry with the catalogue, the analysis label and the URL of the release file the samples were read from.

## Notes

In Figure 3, "inside the cocoon" means a viewing angle within the opening angle of the injected jet, $\theta_0 = 0.2$ rad. The cocoon keeps this opening angle because $\tilde L$, the ratio of the energy density of the jet to the rest-mass energy density of the surrounding gas, stays below 1 for every sample (Tagawa et al. 2022, Appendix A).

## Data

The posterior samples come from the public parameter estimation releases of the LIGO Scientific, Virgo and KAGRA Collaborations for GWTC-2.1, GWTC-3, GWTC-4.1 and GWTC-5.0, hosted on Zenodo. Please cite the corresponding catalogue papers if you use them.

# How many repeating tidal disruption events are we missing?

Code for the paper *How Many Repeating Tidal Disruption Events Are We Missing? Injection Tests of Seven Flare Finders,
Including Machine Learning, in ATLAS and CRTS Light Curves* by Zainab Sohail and Salman Tariq (Institute of Space
Science, University of the Punjab, Lahore, Pakistan). Citation and DOI will be added when the paper is published.

## What the code does

Synthetic repeat flares are injected into the real ATLAS forced-photometry light curves of known tidal disruption
events (TDEs). Seven flare finders (threshold, Bayesian Blocks, Bayesian Blocks with HOP, two template scans, an
autoencoder and a neural-network classifier) search the light curves. Every finder is calibrated to the same
false-alarm rate, measured in the years of data before each TDE. The recovered fraction gives the completeness of a
repeat search, the number of repeats that are missed and the fraction of TDEs that repeat. A look-back in CRTS data
extends the search to earlier flares.

## Data

All input data are public: ATLAS forced photometry (https://fallingstar-data.com/forcedphot/), the Transient Name
Server, TDECat (licence CC BY-NC 4.0, which also provides the CRTS photometry), the ALeRCE broker and IRSA. The
processed light curves and the result tables are archived on Zenodo (DOI to be added).

## How to run

1. Install Python 3.12 and the packages in `requirements.txt` (`pip install -r requirements.txt`).
2. Change `ROOT` at the top of the scripts to your own folder. The scripts expect `01_Data`, `02_Scripts`,
   `03_Processed` and `04_Results` inside it.
3. To download ATLAS data, make your own ATLAS forced-photometry account and save your token in a local file
   (see `atlas_fetch.py`). No token is stored in this repository.
4. Run `python 02_Scripts/00_run_all.py`. The full run takes about 30 minutes on a laptop.

`04_Results/paper_numbers.txt` lists every number used in the paper, so a rerun can be compared with it.

## Scripts

| Script | What it does |
|---|---|
| `00_run_all.py` | runs the whole analysis in order and stops at the first error |
| `atlas_fetch.py` | downloads ATLAS forced photometry (needs your own ATLAS token in a local file) |
| `tns_tde_list.py` | lists the TDEs classified on the Transient Name Server |
| `get_alerce_tns.py` | ZTF alert light curves from the public ALeRCE API |
| `01_prepare_atlas.py` | quality cuts, nightly means, reference-image offsets, main peak |
| `02_injection_recovery.py` | first injection-recovery test at fixed literature thresholds |
| `03_injection_scores.py` | main run: 40 injected repeats per TDE, scores of the seven finders |
| `04_fair_comparison.py` | thresholds at equal false-alarm rate, bootstrap and paired tests |
| `05_candidates_figure.py` | light curves of the real repeat candidates |
| `06_paper_figures.py` | Figures 2 to 7 of the paper |
| `07_missing_fraction.py` | where repeats are lost and the repeat fraction f |
| `08_crts_lookback.py` | CRTS look-back for earlier flares (sign-flipped false alarms) |
| `08b_crts_long_interval.py` | long-interval repeat fraction from CRTS |
| `09_shape_robustness.py` | power-law instead of exponential decline |
| `10_ai_variants.py` | eight unsupervised machine-learning variants |
| `11_review_checks.py` | extra checks (thin machine-learning windows and others) |
| `12_finder_timing.py` | CPU time of each finder |
| `13_langis_comparison.py` | check against the TDECat multi-flare sample |
| `14_ai_seed_test.py` | the two machine-learning finders retrained with 10 random seeds |
| `15_flowchart_figure.py` | Figure 1 (flowchart) |
| `16_completeness_models.py` | logistic regression and gradient-boosted tree models of the completeness (Table 6, Figures 8 and 9) |
| `17_combined_finders.py` | pairs of finders combined with OR and AND rules at equal false-alarm rate (Table 7, Table S2) |
| `18_reviewer_checks.py` | referee-style checks: discrete thresholds, post-peak false flags, photon noise, versions |
| `19_supplementary_vetting_figure.py` | Figure S2 (light curves of flagged TDEs that have no figure in the paper) |
| `20_bayesian_blocks_check.py` | checks that our Bayesian Blocks give the same block edges as Astropy |
| `21_supplementary_injection_figure.py` | Figure S1 (three injected repeats in one TDE: recovered, missed, after the data end) |
| `paper_numbers.py` | every number in the paper, computed from the result files |
| `tns_cone.py, vet_*.py` | vetting of candidate flares (TNS, ATLAS units, ZTF) |

## Note on the code

The analysis code was written with the help of Claude (Anthropic) and checked and run by the authors.

## Licence

MIT, see `LICENSE`.

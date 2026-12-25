# EEG Prediction of Vaso-Occlusive Crises in Sickle Cell Disease

Code for the analyses presented in:

**Identification of a Cerebral Neurophysiological Signature Preceding Vaso-Occlusive Crises in Sickle Cell Disease**

P. Joo, U. Lee, A. Q. Pucka, S. E. Harte, Z. Liu, R. E. Harris, and Y. Wang

## Overview

This repository provides the Python and MATLAB code for the resting EEG analyses of our study:
- **`classification/`**: Nested participant-level classification, session-label permutation test, and ROC/score plot (Figure 2).
- **`sensitivity_analysis/`**: Participant characteristics, pain and treatment-state comparisons (Table 1), and Supplementary Figures S1, S2, and S4.
- **`channel_analysis/`**: Channel-level linear mixed-effects models, wild-bootstrap cluster tests across all five frequency bands (Table S2), and scalp maps (Figures 3 and S3).

## How to Run

Use Python 3.11 (`numpy==1.26.4`, `scipy==1.11.4`, `pandas==2.1.4`, `scikit-learn==1.8.0`, `h5py==3.9.0`, `matplotlib==3.8.0`) and MATLAB R2024b (Statistics and Machine Learning Toolbox, Parallel Computing Toolbox, and EEGLAB 2023.1). The participant-level HDF5 inputs (`EEG_Features_Win30_Ovl15_ROI.h5` and `EEG_Features_Win30_Ovl15_Channel.h5`) are not redistributed and are available from the corresponding authors upon reasonable request; place them in `data/` before running the scripts.

1. **Classification:**
   - Navigate to `classification/` and run `python run_classification.py` (add `--main-only` to skip the 1,000 permutations) to write out-of-fold scores to `work/scores.csv` and summaries to `results/`.
   - Run `python make_fig2.py` to save Figure 2 in `figures/`.

2. **Sensitivity Analysis:**
   - Navigate to `sensitivity_analysis/` and run `python run_sensitivity.py` to generate Table 1 and treatment/pain comparisons in `results/`.
   - Run `python make_supplement.py` (uses `work/scores.csv` from step 1) to save Supplementary Figures S1, S2, and S4 in `figures/`.

3. **Channel Analysis:**
   - Navigate to `channel_analysis/` and run `channel_cluster_analysis.m` in MATLAB to write `results/clusters_period.csv`, `results/clusters_baseline.csv`, `results/table_s2.csv`, and adjusted maps in `work/`.
   - Initialize EEGLAB (e.g., `eeglab nogui`) and run `make_fig3.m` in MATLAB to save Figures 3 and S3 in `figures/`.

## Contact

For questions about the code, please contact Pangyu Joo at pangyuj@umich.edu.

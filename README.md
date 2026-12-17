# Developmental Pleiotropy and Somatic Fitness Inversion in Breast Cancer Susceptibility

Core Python and R scripts implementing the primary statistical models and analyses reported in:

> *Developmental pleiotropy and somatic fitness inversion organize breast cancer susceptibility across germline, tumor, and single-cell axes*

## Repository Contents

| Script | Language | Scope |
| :--- | :--- | :--- |
| `germline_constraint_pleiotropy.py` | Python 3 | Germline evolutionary constraint harmonization, coding-length and target-size null matching, permutation Shapley $R^2$ decomposition, and three-pillar pleiotropy mediation |
| `somatic_dndscv.R` | R (4.4.1) | Somatic positive selection (`dNdScv`) across TCGA-BRCA, PanCanAtlas MC3, and METABRIC, COSMIC v3.4 GRCh37 SBS96 reference export, and MSK-IMPACT FGA summarization |
| `somatic_gmm_and_translation.py` | Python 3 | Somatic two-hit HRD/SBS3 regression, dual-axis Gaussian mixture model (GMM) archetype discovery and out-of-sample projection, LOEUF decile rare-versus-common divergence, exposure-adjusted safety logistic regression, and PRISM drug sensitivity OLS |
| `hbca_singlecell_carrier.py` | Python 3 | Chunkwise sparse Human Breast Cell Atlas (HBCA) `.h5ad` streaming, epithelial lineage polarity and proliferative surge profiling, unsorted *BRCA1/2* carrier CLR composition, and within-state carrier differential expression |

## Software Requirements

- **Python**: Tested with Python 3.14.8 (`numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, `h5py`)
- **R**: Tested with R 4.4.1 (`dndscv` 0.0.1.0)

Install Python dependencies:
```bash
pip install numpy pandas scipy statsmodels scikit-learn h5py
```

## Usage

Each script accepts command-line arguments specifying the local input data directory and output directory (run with `--help` to view full options):

```bash
python germline_constraint_pleiotropy.py --help
Rscript somatic_dndscv.R --data-dir /path/to/somatic_data --out-dir /path/to/results --rlib /path/to/R_libs
python somatic_gmm_and_translation.py --help
python hbca_singlecell_carrier.py --help
```

## Data Availability

All analyses rely exclusively on publicly available summary-level datasets (including gnomAD v4.1, GeneBayes, BRIDGES, CARRIERS, BCAC, FinnGen R12, TCGA-BRCA, PanCanAtlas MC3, METABRIC, MSK-IMPACT, DepMap/PRISM, Open Targets, ChEMBL, and the Human Breast Cell Atlas). Full dataset versions and accession links are detailed in the manuscript Methods and Additional File 2.

## License

This code is released under the [MIT License](LICENSE).

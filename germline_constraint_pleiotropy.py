#!/usr/bin/env python3
"""Germline evolutionary constraint harmonization, target-size null matching,
permutation Shapley R^2 decomposition, and three-pillar pleiotropy mediation."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, mannwhitneyu, rankdata, spearmanr
from statsmodels.stats.multitest import multipletests

ESTABLISHED_BC = [
    "BRCA1", "BRCA2", "PALB2", "TP53", "PTEN", "CDH1", "STK11", "NF1",
    "ATM", "CHEK2", "BARD1", "RAD51C", "RAD51D", "MAP3K1", "CDKN2A", "ATRIP",
]


def filter_canonical_gnomad(gnomad_df: pd.DataFrame) -> pd.DataFrame:
    df = gnomad_df.copy()
    df = df[df["transcript"].astype(str).str.startswith("ENST")]
    df = df[df["gene_id"].astype(str).str.startswith("ENSG")]
    chroms = {f"chr{c}" for c in list(range(1, 23)) + ["X"]}
    if "chromosome" in df.columns:
        df = df[df["chromosome"].astype(str).isin(chroms)]
    df["mane_rank"] = df.get("mane_select", False).astype(int)
    df["canon_rank"] = df.get("canonical", False).astype(int)
    df = df.sort_values(
        ["gene", "mane_rank", "canon_rank", "lof.exp", "cds_length"],
        ascending=[True, False, False, False, False],
    )
    return df.drop_duplicates(subset=["gene"], keep="first").drop(columns=["mane_rank", "canon_rank"])


def ivw_meta_or(or1: float, lo1: float, hi1: float, or2: float, lo2: float, hi2: float) -> tuple[float, float]:
    est = []
    for or_v, lo_v, hi_v in ((or1, lo1, hi1), (or2, lo2, hi2)):
        if np.isfinite(or_v) and or_v > 0 and np.isfinite(lo_v) and np.isfinite(hi_v) and hi_v > lo_v > 0:
            se = (np.log(hi_v) - np.log(lo_v)) / (2.0 * 1.96)
            if se > 0:
                est.append((np.log(or_v), se))
    if not est:
        return np.nan, np.nan
    if len(est) == 1:
        return float(np.exp(est[0][0])), float(est[0][1])
    weights = np.array([1.0 / (s ** 2) for _, s in est])
    betas = np.array([b for b, _ in est])
    meta_b = float(np.sum(weights * betas) / np.sum(weights))
    meta_se = float(np.sqrt(1.0 / np.sum(weights)))
    return float(np.exp(meta_b)), meta_se


def match_target_size_null(df: pd.DataFrame, target_mask: np.ndarray, ratio: int = 10, seed: int = 42) -> pd.DataFrame:
    work = df.copy()
    work["log_cds_length"] = np.log1p(work["cds_length"].clip(lower=0))
    work["log_lof_exp"] = np.log1p(work["lof.exp"].clip(lower=0))
    pool = (~target_mask) & work[["log_cds_length", "log_lof_exp"]].notna().all(axis=1).to_numpy()
    targets = work.loc[target_mask, ["gene", "log_cds_length", "log_lof_exp"]].dropna()
    bg = work.loc[pool, ["gene", "log_cds_length", "log_lof_exp"]].copy()

    mu = bg[["log_cds_length", "log_lof_exp"]].mean()
    sd = bg[["log_cds_length", "log_lof_exp"]].std().replace(0.0, 1.0)
    z_t = ((targets[["log_cds_length", "log_lof_exp"]] - mu) / sd).to_numpy()
    z_b = ((bg[["log_cds_length", "log_lof_exp"]] - mu) / sd).to_numpy()

    tree = cKDTree(z_b)
    _, nbrs = tree.query(z_t, k=min(len(bg), ratio * 8))
    rng = np.random.default_rng(seed)
    used = set()
    matched_rows = []
    for idx_t in rng.permutation(len(targets)):
        picked = 0
        for j in np.atleast_1d(nbrs[idx_t]):
            g_bg = str(bg.iloc[int(j)]["gene"])
            if g_bg not in used:
                used.add(g_bg)
                matched_rows.append(g_bg)
                picked += 1
                if picked >= ratio:
                    break
    out = work[work["gene"].isin(matched_rows)].copy()
    ks_cds = ks_2samp(work.loc[target_mask, "cds_length"].dropna(), out["cds_length"].dropna())
    ks_exp = ks_2samp(work.loc[target_mask, "lof.exp"].dropna(), out["lof.exp"].dropna())
    out.attrs["ks_p_cds"] = float(ks_cds.pvalue)
    out.attrs["ks_p_exp"] = float(ks_exp.pvalue)
    return out


def partial_spearman(x: np.ndarray, y: np.ndarray, covars: np.ndarray) -> tuple[float, float, int]:
    valid = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(covars), axis=1)
    n = int(valid.sum())
    if n < covars.shape[1] + 5:
        return np.nan, np.nan, n
    rx = rankdata(x[valid])
    ry = rankdata(y[valid])
    Z = np.column_stack([np.ones(n)] + [rankdata(covars[valid, j]) for j in range(covars.shape[1])])
    res_x = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    res_y = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r_val, p_raw = spearmanr(res_x, res_y)
    return float(r_val), float(p_raw), n


def shapley_r2(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    p = X.shape[1]
    data = np.column_stack([X, y])
    cov = np.cov(data, rowvar=False, ddof=1)
    sxx = cov[:p, :p]
    sxy = cov[:p, p]
    syy = float(cov[p, p])
    r2_sub = np.zeros(1 << p, dtype=float)
    for mask in range(1, 1 << p):
        idx = [i for i in range(p) if (mask >> i) & 1]
        sub_x = sxx[np.ix_(idx, idx)]
        sub_y = sxy[idx]
        beta = np.linalg.lstsq(sub_x, sub_y, rcond=None)[0]
        r2_sub[mask] = max(0.0, min(1.0, float(sub_y @ beta) / max(syy, 1e-12)))

    fact = [1] * (p + 1)
    for k in range(2, p + 1):
        fact[k] = fact[k - 1] * k
    phi = np.zeros(p, dtype=float)
    full_mask = (1 << p) - 1
    for i in range(p):
        others = full_mask ^ (1 << i)
        s = others
        while True:
            k = s.bit_count()
            w = (fact[k] * fact[p - k - 1]) / fact[p]
            phi[i] += w * (r2_sub[s | (1 << i)] - r2_sub[s])
            if s == 0:
                break
            s = (s - 1) & others
    return phi, float(r2_sub[full_mask])


def bootstrap_shapley_ols(
    df: pd.DataFrame,
    predictors: list[str],
    target: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    sub = df[predictors + [target]].dropna().copy()
    X = sub[predictors].to_numpy(dtype=float)
    y = sub[target].to_numpy(dtype=float)
    X_std = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
    fit = sm.OLS(y, sm.add_constant(X_std)).fit(cov_type="HC3")
    phi_obs, total_r2 = shapley_r2(X_std, y)

    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(predictors)), dtype=float)
    n = len(y)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b], _ = shapley_r2(X_std[idx], y[idx])

    rows = []
    for i, col in enumerate(predictors):
        rows.append({
            "predictor": col,
            "target": target,
            "n": n,
            "std_beta": float(fit.params[i + 1]),
            "hc3_p": float(fit.pvalues[i + 1]),
            "shapley_r2": float(phi_obs[i]),
            "ci95_lo": float(np.percentile(boots[:, i], 2.5)),
            "ci95_hi": float(np.percentile(boots[:, i], 97.5)),
            "model_r2": total_r2,
        })
    return pd.DataFrame(rows)


def compute_gtex_tau(tpm_matrix: pd.DataFrame) -> pd.Series:
    log_tpm = np.log2(tpm_matrix.clip(lower=0.0) + 1.0)
    row_max = log_tpm.max(axis=1)
    tau = pd.Series(np.nan, index=log_tpm.index, dtype=float)
    valid = row_max > 0
    normed = log_tpm.loc[valid].div(row_max.loc[valid], axis=0)
    tau.loc[valid] = (1.0 - normed).sum(axis=1) / max(log_tpm.shape[1] - 1, 1)
    return tau


def evaluate_pleiotropy_and_mediation(df: pd.DataFrame, n_boot: int = 5000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    work["log10_s_het"] = np.log10(work["s_het"].clip(lower=1e-8))
    work["neg_loeuf"] = -work["LOEUF"]
    work["log_cds_length"] = np.log1p(work["cds_length"].clip(lower=0))
    work["log_lof_exp"] = np.log1p(work["lof.exp"].clip(lower=0))

    # 1. Three-pillar correlation summary adjusting for target size
    covs = work[["log_cds_length", "log_lof_exp"]].to_numpy(dtype=float)
    pillars = ["hpo_ad_non_terms", "hpo_ar_non_sys", "gtex_tau", "ukb_gwas_n_dis_noncancer", "fg_gwas_n_dis_noncancer", "fg_lof_n_noncancer"]
    pillar_rows = []
    for col in pillars:
        if col not in work.columns:
            continue
        r_s, p_raw, n_val = spearmanr(work["log10_s_het"], work[col], nan_policy="omit"), np.nan, int(work[["log10_s_het", col]].notna().all(axis=1).sum())
        pr_r, pr_p, pr_n = partial_spearman(work["log10_s_het"].to_numpy(), work[col].to_numpy(), covs)
        pillar_rows.append({
            "feature": col,
            "spearman_r": float(r_s.statistic),
            "spearman_p": float(r_s.pvalue),
            "n": n_val,
            "partial_r_size": pr_r,
            "partial_p_size": pr_p,
            "partial_n": pr_n,
        })
    pillar_df = pd.DataFrame(pillar_rows)
    if not pillar_df.empty:
        pillar_df["fdr"] = multipletests(pillar_df["spearman_p"].fillna(1.0), method="fdr_bh")[1]

    # 2. Nested incremental R^2 & shared-variance attenuation predicting log10(s_het)
    blocks = [
        ("M0_TargetSize", ["log_cds_length", "log_lof_exp"]),
        ("M1_Penetrance", ["log_cds_length", "log_lof_exp", "logOR_BC_consortium"]),
        ("M2_Expression", ["log_cds_length", "log_lof_exp", "gtex_tau", "gtex_breast_log2tpm"]),
        ("M3_Pleiotropy", ["log_cds_length", "log_lof_exp", "gtex_tau", "gtex_breast_log2tpm", "hpo_ad_non_terms"]),
        ("M4_FullMediation", ["log_cds_length", "log_lof_exp", "gtex_tau", "gtex_breast_log2tpm", "hpo_ad_non_terms", "ukb_gwas_n_dis_noncancer", "fg_gwas_n_dis_noncancer"]),
    ]
    avail_cols = sorted({c for _, cols in blocks for c in cols if c in work.columns})
    med_sub = work[avail_cols + ["log10_s_het"]].dropna().copy()
    y_m = med_sub["log10_s_het"].to_numpy(dtype=float)
    med_rows = []
    for label, cols in blocks:
        use_cols = [c for c in cols if c in med_sub.columns]
        fit = sm.OLS(y_m, sm.add_constant(med_sub[use_cols])).fit(cov_type="HC3")
        med_rows.append({"model": label, "n": len(y_m), "n_predictors": len(use_cols), "r2": float(fit.rsquared), "adj_r2": float(fit.rsquared_adj)})

    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(y_m))
    bio_cols = [c for c in ["gtex_tau", "gtex_breast_log2tpm", "hpo_ad_non_terms"] if c in med_sub.columns]
    if "ddg2p_monoallelic" in work.columns and bio_cols:
        sub_att = work[bio_cols + ["ddg2p_monoallelic", "log10_s_het"]].dropna().copy()
        att_vals = []
        for _ in range(n_boot):
            b_idx = rng.integers(0, len(sub_att), size=len(sub_att))
            sb = sub_att.iloc[b_idx]
            b_tot = sm.OLS(sb["log10_s_het"], sm.add_constant(sb["ddg2p_monoallelic"])).fit().params.iloc[1]
            b_dir = sm.OLS(sb["log10_s_het"], sm.add_constant(sb[["ddg2p_monoallelic"] + bio_cols])).fit().params.iloc[1]
            if abs(b_tot) > 1e-8:
                att_vals.append(100.0 * (b_tot - b_dir) / b_tot)
        if att_vals:
            med_rows.append({
                "model": "SharedVariance_Attenuation_Pct",
                "n": len(sub_att),
                "n_predictors": len(bio_cols) + 1,
                "r2": float(np.median(att_vals)),
                "adj_r2": float(np.percentile(att_vals, 2.5)),
                "ci95_hi": float(np.percentile(att_vals, 97.5)),
            })

    return pillar_df, pd.DataFrame(med_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run germline constraint, Shapley R^2, and pleiotropy mediation analyses.")
    parser.add_argument("--master", type=Path, required=True, help="Harmonized 18,040-gene pleiotropy master TSV.")
    parser.add_argument("--gnomad", type=Path, help="Optional raw gnomAD v4.1 constraint TSV for MANE filtering.")
    parser.add_argument("--gtex", type=Path, help="Optional GTEx median TPM GCT for 50-tissue tau verification.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/germline"), help="Output directory for summary TSVs.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap iterations for Shapley and mediation CIs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(args.master, sep="\t", low_memory=False)
    if args.gnomad and args.gnomad.exists():
        gnomad_clean = filter_canonical_gnomad(pd.read_csv(args.gnomad, sep="\t", low_memory=False))
        gnomad_clean.to_csv(args.output_dir / "gnomad_canonical_filtered.tsv", sep="\t", index=False)
    if args.gtex and args.gtex.exists():
        gtex_mat = pd.read_csv(args.gtex, sep="\t", skiprows=2).set_index("Description").select_dtypes(include=[np.number])
        compute_gtex_tau(gtex_mat).to_csv(args.output_dir / "gtex_tau_recomputed.tsv", sep="\t")

    master["log10_s_het"] = np.log10(master["s_het"].clip(lower=1e-8))
    master["neg_loeuf"] = -master["LOEUF"]
    master["log_cds_length"] = np.log1p(master["cds_length"].clip(lower=0))
    master["log_lof_exp"] = np.log1p(master["lof.exp"].clip(lower=0))

    est_mask = master["gene"].isin(ESTABLISHED_BC).to_numpy()
    matched_null = match_target_size_null(master, est_mask, ratio=10, seed=args.seed)
    matched_null.to_csv(args.output_dir / "matched_null_1to10.tsv", sep="\t", index=False)

    bc_sub = master[master.get("is_candidate_bc", 0).astype(bool) | est_mask].copy()
    predictors = [c for c in ["ddg2p_monoallelic", "log_cds_length", "log_lof_exp", "logOR_BC_consortium"] if c in bc_sub.columns]
    if len(predictors) >= 3:
        shap_loeuf = bootstrap_shapley_ols(bc_sub, predictors, "neg_loeuf", n_boot=args.n_boot, seed=args.seed)
        shap_shet = bootstrap_shapley_ols(bc_sub, predictors, "log10_s_het", n_boot=args.n_boot, seed=args.seed)
        pd.concat([shap_loeuf, shap_shet], ignore_index=True).to_csv(args.output_dir / "shapley_decomposition.tsv", sep="\t", index=False)

    pillar_df, med_df = evaluate_pleiotropy_and_mediation(master, n_boot=args.n_boot, seed=args.seed)
    pillar_df.to_csv(args.output_dir / "three_pillar_pleiotropy.tsv", sep="\t", index=False)
    med_df.to_csv(args.output_dir / "pleiotropy_mediation_ladder.tsv", sep="\t", index=False)
    print(f"Saved germline constraint and pleiotropy summaries to {args.output_dir}")


if __name__ == "__main__":
    main()

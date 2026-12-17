#!/usr/bin/env python3
"""Somatic two-hit HRD/SBS3 regression, dual-axis GMM archetype discovery and out-of-sample
projection, LOEUF decile rare-vs-common divergence, exposure-adjusted safety logit, and PRISM OLS."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import nnls
from scipy.stats import fisher_exact, kruskal, mannwhitneyu, ttest_ind
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler
from statsmodels.stats.multitest import multipletests

AXIS1_FEATURES = ["depmap_breast_essentiality", "depmap_pancan_essentiality", "tcga_brca_hrd_beta_adj"]
AXIS2_FEATURES = ["log10_s_het", "neg_loeuf", "tcga_brca_log10_wmax", "tcga_pancan_log10_wmax"]
ALL_7_FEATURES = AXIS1_FEATURES + AXIS2_FEATURES


def empirical_bayes_loh(n_loh: np.ndarray, n_total: np.ndarray, prior_strength: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    valid = (n_total > 0) & np.isfinite(n_loh) & np.isfinite(n_total)
    p0 = float(np.sum(n_loh[valid]) / max(np.sum(n_total[valid]), 1.0))
    a0, b0 = prior_strength * p0, prior_strength * (1.0 - p0)
    rate = np.full(len(n_total), np.nan, dtype=float)
    se = np.full(len(n_total), np.nan, dtype=float)
    rate[valid] = (n_loh[valid] + a0) / (n_total[valid] + a0 + b0)
    se[valid] = np.sqrt(rate[valid] * (1.0 - rate[valid]) / (n_total[valid] + a0 + b0 + 1.0))
    return rate, se


def fast_ols_hc3(y: np.ndarray, g: np.ndarray, X_cov: np.ndarray) -> tuple[float, float, float]:
    X = np.column_stack([np.ones(len(y)), g, X_cov])
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    h = np.clip(np.sum((X @ xtx_inv) * X, axis=1), 0.0, 0.99)
    w = (resid ** 2) / ((1.0 - h) ** 2)
    meat = X.T @ (X * w[:, None])
    cov_hc3 = xtx_inv @ meat @ xtx_inv
    se_g = float(np.sqrt(max(cov_hc3[1, 1], 1e-18)))
    t_val = float(beta[1]) / se_g
    from scipy.stats import t as student_t
    p_val = float(2.0 * student_t.sf(abs(t_val), df=max(len(y) - X.shape[1], 1)))
    return float(beta[1]), se_g, p_val


def decompose_sbs3_nnls(snv_96_mat: np.ndarray, cosmic_96_mat: np.ndarray, sbs3_col: int = 2) -> np.ndarray:
    n_tumors = snv_96_mat.shape[0]
    sbs3_frac = np.zeros(n_tumors, dtype=float)
    for i in range(n_tumors):
        counts = snv_96_mat[i]
        tot = float(np.sum(counts))
        if tot <= 0:
            continue
        weights, _ = nnls(cosmic_96_mat, counts)
        w_sum = float(np.sum(weights))
        sbs3_frac[i] = float(weights[sbs3_col] / w_sum) if w_sum > 0 else 0.0
    return sbs3_frac


def compute_dual_axis_scores(df: pd.DataFrame, ref_stats: dict | None = None) -> tuple[pd.DataFrame, dict]:
    work = df.copy()
    if "log10_s_het" not in work.columns and "s_het" in work.columns:
        work["log10_s_het"] = np.log10(work["s_het"].clip(lower=1e-8))
    if "neg_loeuf" not in work.columns and "LOEUF" in work.columns:
        work["neg_loeuf"] = -work["LOEUF"]
    stats = {} if ref_stats is None else dict(ref_stats)
    z_cols = {}
    for col in ALL_7_FEATURES:
        vals = work[col].astype(float)
        if ref_stats is None:
            mu = float(vals.mean(skipna=True))
            sd = float(vals.std(skipna=True, ddof=1))
            sd = sd if (np.isfinite(sd) and sd > 0) else 1.0
            stats[col] = (mu, sd)
        else:
            mu, sd = stats[col]
        z_cols[col] = (vals - mu) / sd
    z_df = pd.DataFrame(z_cols, index=work.index)
    work["axis1_hr_essentiality"] = z_df[AXIS1_FEATURES].mean(axis=1, skipna=True)
    work["axis2_somatic_constraint"] = z_df[AXIS2_FEATURES].mean(axis=1, skipna=True)
    return work, stats


def map_cluster_names(labels: np.ndarray, genes: pd.Series) -> dict[int, str]:
    g_to_c = dict(zip(genes.astype(str), labels))
    c_hr = g_to_c.get("BRCA1")
    c_syn = g_to_c.get("TP53")
    mapping = {}
    if c_hr is not None:
        mapping[int(c_hr)] = "Arch1_HR_Caretaker"
    if c_syn is not None and int(c_syn) not in mapping:
        mapping[int(c_syn)] = "Arch3_Syndromic_Driver"
    for c in sorted(set(int(x) for x in labels)):
        if c not in mapping:
            mapping[c] = "Arch2_Checkpoint"
    return mapping


def fit_dual_axis_gmm(
    df: pd.DataFrame,
    discovery_mask: np.ndarray,
    oos_mask: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    disc_raw = df.loc[discovery_mask].copy()
    disc_scored, ref_stats = compute_dual_axis_scores(disc_raw, ref_stats=None)
    valid_disc = disc_scored[["axis2_somatic_constraint", "axis1_hr_essentiality", "log10_s_het"]].notna().all(axis=1)
    fit_df = disc_scored.loc[valid_disc].copy()

    scaler = RobustScaler()
    X_disc = scaler.fit_transform(fit_df[["axis2_somatic_constraint", "axis1_hr_essentiality"]].to_numpy(dtype=float))
    gmm = GaussianMixture(n_components=3, covariance_type="diag", reg_covar=0.02, n_init=50, random_state=seed)
    raw_lbl = gmm.fit_predict(X_disc)
    cmap = map_cluster_names(raw_lbl, fit_df["gene"])
    probs = gmm.predict_proba(X_disc)
    fit_df["gmm_archetype"] = [cmap[int(c)] for c in raw_lbl]
    fit_df["gmm_max_posterior"] = probs.max(axis=1)

    rng = np.random.default_rng(seed)
    boot_aris = []
    for b in range(n_boot):
        idx = rng.integers(0, len(fit_df), size=len(fit_df))
        gb = GaussianMixture(n_components=3, covariance_type="diag", reg_covar=0.02, n_init=10, random_state=seed + b)
        pred_b = gb.fit_predict(X_disc) if len(set(raw_lbl[idx])) < 3 else gb.fit(X_disc[idx]).predict(X_disc)
        boot_aris.append(float(adjusted_rand_score(raw_lbl, pred_b)))

    # Alternative 7-feature sensitivity check (median-imputing missing HRD beta)
    X7 = fit_df[ALL_7_FEATURES].copy()
    X7 = X7.fillna(X7.median(numeric_only=True))
    X7_sc = RobustScaler().fit_transform(X7.to_numpy(dtype=float))
    gmm7 = GaussianMixture(n_components=3, covariance_type="diag", reg_covar=0.02, n_init=50, random_state=seed)
    lbl7 = gmm7.fit_predict(X7_sc)
    cmap7 = map_cluster_names(lbl7, fit_df["gene"])
    fit_df["gmm_7d_archetype"] = [cmap7[int(c)] for c in lbl7]
    ari_7d = float(adjusted_rand_score(fit_df["gmm_archetype"], fit_df["gmm_7d_archetype"]))

    diag = {
        "n_discovery": len(fit_df),
        "bic": float(gmm.bic(X_disc)),
        "aic": float(gmm.aic(X_disc)),
        "silhouette": float(silhouette_score(X_disc, raw_lbl)),
        "boot_ari_median": float(np.median(boot_aris)),
        "ari_vs_7d": ari_7d,
    }

    if oos_mask is not None and oos_mask.any():
        oos_raw = df.loc[oos_mask].copy()
        oos_scored, _ = compute_dual_axis_scores(oos_raw, ref_stats=ref_stats)
        valid_oos = oos_scored[["axis2_somatic_constraint", "axis1_hr_essentiality", "log10_s_het"]].notna().all(axis=1)
        X_oos = scaler.transform(oos_scored.loc[valid_oos, ["axis2_somatic_constraint", "axis1_hr_essentiality"]].to_numpy(dtype=float))
        oos_lbl = gmm.predict(X_oos)
        oos_scored.loc[valid_oos, "gmm_archetype"] = [cmap[int(c)] for c in oos_lbl]
        oos_scored.loc[valid_oos, "gmm_max_posterior"] = gmm.predict_proba(X_oos).max(axis=1)
        oos_scored["cohort_split"] = "OOS_PanCan"
        fit_df["cohort_split"] = "Discovery_BC"
        return pd.concat([fit_df, oos_scored], ignore_index=True), diag
    fit_df["cohort_split"] = "Discovery_BC"
    return fit_df, diag


def compute_loeuf_decile_com(
    df: pd.DataFrame,
    z_col: str,
    mode: str = "risk_tail",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    sub = df[["loeuf_decile", "LOEUF", z_col]].dropna().copy()
    if mode == "risk_tail":
        val = (sub[z_col] > 1.96).astype(float) - 0.025
    elif mode == "tail_asym":
        val = (sub[z_col] > 1.96).astype(float) - (sub[z_col] < -1.96).astype(float)
    else:
        hit = (sub[z_col] >= 0.5).astype(float)
        val = hit - float(hit.mean())
    sub["val"] = val.clip(lower=0.0) if mode in ("risk_tail", "tail_asym") else val

    def _com(frame: pd.DataFrame) -> float:
        by_d = frame.groupby("loeuf_decile")["val"].mean().reindex(range(1, 11), fill_value=0.0).clip(lower=0.0)
        tot = float(by_d.sum())
        return float(np.sum(np.arange(1, 11) * by_d.to_numpy()) / tot) if tot > 0 else np.nan

    com_obs = _com(sub)
    rng = np.random.default_rng(seed)
    groups = [g for _, g in sub.groupby("loeuf_decile")]
    boots = []
    for _ in range(n_boot):
        sampled = pd.concat([g.iloc[rng.integers(0, len(g), size=len(g))] for g in groups], ignore_index=True)
        boots.append(_com(sampled))
    boots_arr = np.asarray(boots, dtype=float)
    return {
        "track": z_col,
        "mode": mode,
        "com_obs": com_obs,
        "ci95_lo": float(np.nanpercentile(boots_arr, 2.5)),
        "ci95_hi": float(np.nanpercentile(boots_arr, 97.5)),
    }


def fit_exposure_adjusted_safety_logit(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["log10_s_het"] = np.log10(work["s_het"].clip(lower=1e-8))
    work["log1p_drugs"] = np.log1p(work["ot_n_clinical_drugs"].fillna(0).clip(lower=0))
    models = [
        ("SafetyAll_Unadj", work["ot_clinical_stage_rank"] >= 1, ["log10_s_het"], "ot_has_safety_event"),
        ("SafetyAll_ExpAdj", work["ot_clinical_stage_rank"] >= 1, ["log10_s_het", "log1p_drugs", "ot_clinical_stage_rank"], "ot_has_safety_event"),
        ("NonToxCast_ExpAdj", work["ot_clinical_stage_rank"] >= 1, ["log10_s_het", "log1p_drugs", "ot_clinical_stage_rank"], "ot_has_safety_nontoxcast"),
        ("DrugWarning_LateStage", work["ot_clinical_stage_rank"] >= 4, ["log10_s_het", "log1p_drugs", "ot_clinical_stage_rank"], "ot_has_drug_warning"),
    ]
    rows = []
    for name, mask, cols, target in models:
        if target not in work.columns:
            continue
        sub = work.loc[mask, cols + [target]].dropna()
        if len(sub) < 30 or sub[target].nunique() < 2:
            continue
        fit = sm.Logit(sub[target].astype(int), sm.add_constant(sub[cols])).fit(disp=False)
        b = float(fit.params["log10_s_het"])
        se = float(fit.bse["log10_s_het"])
        rows.append({
            "model": name,
            "n": len(sub),
            "or_per_log10_shet": float(np.exp(b)),
            "ci95_lo": float(np.exp(b - 1.96 * se)),
            "ci95_hi": float(np.exp(b + 1.96 * se)),
            "p_value": float(fit.pvalues["log10_s_het"]),
        })
    return pd.DataFrame(rows)


def run_prism_lineage_ols(lfc_mat: np.ndarray, mut_vec: np.ndarray, lineages: np.ndarray) -> pd.DataFrame:
    from scipy.stats import t as student_t
    n_drugs, n_lines = lfc_mat.shape
    finite_masks = np.isfinite(lfc_mat)
    groups: dict[bytes, list[int]] = {}
    for i in range(n_drugs):
        groups.setdefault(finite_masks[i].tobytes(), []).append(i)

    betas = np.full(n_drugs, np.nan)
    ses = np.full(n_drugs, np.nan)
    pvals = np.full(n_drugs, np.nan)
    n_mut_arr = np.zeros(n_drugs, dtype=int)
    n_wt_arr = np.zeros(n_drugs, dtype=int)

    for key_bytes, row_indices in groups.items():
        mask = np.frombuffer(key_bytes, dtype=bool)
        lin_sub = lineages[mask]
        counts = pd.Series(lin_sub).value_counts()
        keep_lin = mask & np.isin(lineages, counts[counts >= 2].index.to_numpy())
        if keep_lin.sum() < 20:
            continue
        g_sub = mut_vec[keep_lin].astype(float)
        if g_sub.sum() < 3 or (len(g_sub) - g_sub.sum()) < 5:
            continue
        lin_dummies = pd.get_dummies(lineages[keep_lin], drop_first=True, dtype=float).to_numpy()
        Z = np.column_stack([np.ones(len(g_sub)), lin_dummies]) if lin_dummies.size else np.ones((len(g_sub), 1))
        Q, _ = np.linalg.qr(Z, mode="reduced")
        g_res = g_sub - Q @ (Q.T @ g_sub)
        gss = float(np.sum(g_res ** 2))
        if gss <= 1e-12:
            continue
        df_res = len(g_sub) - Q.shape[1] - 1
        if df_res <= 2:
            continue

        Y = lfc_mat[np.ix_(row_indices, keep_lin)]
        Y_res = Y - (Y @ Q) @ Q.T
        b_blk = (Y_res @ g_res) / gss
        rss_blk = np.sum((Y_res - np.outer(b_blk, g_res)) ** 2, axis=1)
        se_blk = np.sqrt(np.maximum(rss_blk / (df_res * gss), 1e-18))
        p_blk = 2.0 * student_t.sf(np.abs(b_blk / se_blk), df=df_res)

        betas[row_indices] = b_blk
        ses[row_indices] = se_blk
        pvals[row_indices] = p_blk
        n_mut_arr[row_indices] = int(g_sub.sum())
        n_wt_arr[row_indices] = int(len(g_sub) - g_sub.sum())

    valid = np.isfinite(pvals)
    fdr = np.full(n_drugs, np.nan)
    if valid.any():
        fdr[valid] = multipletests(pvals[valid], method="fdr_bh")[1]
    return pd.DataFrame({
        "beta": betas, "se": ses, "p_value": pvals, "fdr": fdr,
        "n_mut": n_mut_arr, "n_wt": n_wt_arr,
    })


def run_breast_prism_tests(lfc_mat: np.ndarray, mut_vec: np.ndarray) -> pd.DataFrame:
    rows = []
    for i in range(lfc_mat.shape[0]):
        vals = lfc_mat[i]
        ok = np.isfinite(vals)
        v_mut = vals[ok & (mut_vec == 1)]
        v_wt = vals[ok & (mut_vec == 0)]
        if len(v_mut) < 2 or len(v_wt) < 5:
            rows.append({"delta_lfc": np.nan, "welch_p": np.nan, "mwu_p": np.nan})
            continue
        _, p_t = ttest_ind(v_mut, v_wt, equal_var=False)
        _, p_u = mannwhitneyu(v_mut, v_wt, alternative="two-sided")
        rows.append({
            "delta_lfc": float(np.mean(v_mut) - np.mean(v_wt)),
            "welch_p": float(p_t),
            "mwu_p": float(p_u),
        })
    out = pd.DataFrame(rows)
    ok_p = out["welch_p"].notna()
    out["fdr"] = np.nan
    if ok_p.any():
        out.loc[ok_p, "fdr"] = multipletests(out.loc[ok_p, "welch_p"], method="fdr_bh")[1]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run somatic dual-axis GMM, LOEUF divergence, target safety, and PRISM analyses.")
    parser.add_argument("--master", type=Path, required=True, help="Integrated somatic and GWAS/translational master TSV.")
    parser.add_argument("--prism-lfc", type=Path, help="Optional PRISM 24Q2 drug x cell-line LFC matrix CSV.")
    parser.add_argument("--prism-meta", type=Path, help="Optional DepMap cell-line lineage and mutation metadata TSV.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/somatic_translation"), help="Output directory.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap iterations for GMM ARI and LOEUF CoM.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(args.master, sep="\t", low_memory=False)
    disc_mask = (master.get("is_established_bc", 0).astype(bool) | master.get("is_candidate_bc", 0).astype(bool)).to_numpy()
    oos_mask = master.get("is_oos_pancan_cpg", 0).astype(bool).to_numpy()

    gmm_df, gmm_diag = fit_dual_axis_gmm(master, disc_mask, oos_mask=oos_mask, n_boot=args.n_boot, seed=args.seed)
    gmm_df.to_csv(args.output_dir / "gmm_archetypes_discovery_and_oos.tsv", sep="\t", index=False)
    pd.DataFrame([gmm_diag]).to_csv(args.output_dir / "gmm_diagnostics.tsv", sep="\t", index=False)

    safety_df = fit_exposure_adjusted_safety_logit(master)
    if not safety_df.empty:
        safety_df.to_csv(args.output_dir / "opentargets_safety_logit.tsv", sep="\t", index=False)

    if "wilcox_bcac_ptv_z" in master.columns and "loeuf_decile" in master.columns:
        com_rows = [
            compute_loeuf_decile_com(master, "wilcox_bcac_ptv_z", mode="risk_tail", n_boot=args.n_boot, seed=args.seed),
            compute_loeuf_decile_com(master, "wilcox_bcac_ptv_z", mode="tail_asym", n_boot=args.n_boot, seed=args.seed),
        ]
        if "l2g_bc_any_max" in master.columns:
            com_rows.append(compute_loeuf_decile_com(master, "l2g_bc_any_max", mode="l2g", n_boot=args.n_boot, seed=args.seed))
        pd.DataFrame(com_rows).to_csv(args.output_dir / "loeuf_decile_com.tsv", sep="\t", index=False)

    if args.prism_lfc and args.prism_meta and args.prism_lfc.exists() and args.prism_meta.exists():
        lfc_df = pd.read_csv(args.prism_lfc, index_col=0)
        meta_df = pd.read_csv(args.prism_meta, sep="\t")
        common = [c for c in meta_df["ModelID"].astype(str) if c in lfc_df.columns]
        meta_df = meta_df.set_index("ModelID").loc[common]
        lfc_mat = lfc_df[common].to_numpy(dtype=float)
        ols_res = run_prism_lineage_ols(lfc_mat, meta_df["mut_group"].to_numpy(), meta_df["lineage"].to_numpy())
        ols_res["drug_name"] = lfc_df.index.astype(str)
        ols_res.to_csv(args.output_dir / "prism_lineage_ols.tsv", sep="\t", index=False)

    print(f"Saved somatic GMM and translational outputs to {args.output_dir}")


if __name__ == "__main__":
    main()

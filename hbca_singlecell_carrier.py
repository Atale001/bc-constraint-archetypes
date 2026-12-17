#!/usr/bin/env python3
"""Chunkwise sparse Human Breast Cell Atlas .h5ad streaming, lineage polarity and
proliferative surge profiling, unsorted BRCA1/2 CLR composition, and within-state carrier DE."""

import argparse
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, t as student_t
from statsmodels.stats.multitest import multipletests


def decode_bytes_array(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind in ("S", "O"):
        out = []
        for x in arr:
            if isinstance(x, (bytes, np.bytes_)):
                out.append(x.decode("utf-8", errors="replace"))
            elif x is None:
                out.append("")
            else:
                out.append(str(x))
        return np.array(out, dtype=object)
    return arr.astype(object) if arr.dtype.kind == "U" else arr


def read_h5_column(group: h5py.Group, col: str, legacy_cats: h5py.Group | None) -> pd.Series:
    obj = group[col]
    if isinstance(obj, h5py.Group):
        cats = decode_bytes_array(obj["categories"][:])
        codes = obj["codes"][:]
        return pd.Series(pd.Categorical.from_codes(codes, categories=pd.Index(cats)))
    arr = obj[:]
    if legacy_cats is not None and col in legacy_cats:
        cats = decode_bytes_array(legacy_cats[col][:])
        return pd.Series(pd.Categorical.from_codes(arr, categories=pd.Index(cats)))
    if "categories" in obj.attrs and isinstance(obj.attrs["categories"], h5py.Reference):
        cats = decode_bytes_array(group.file[obj.attrs["categories"]][:])
        return pd.Series(pd.Categorical.from_codes(arr, categories=pd.Index(cats)))
    return pd.Series(decode_bytes_array(arr))


def read_h5_dataframe(group: h5py.Group) -> pd.DataFrame:
    idx_name = group.attrs.get("_index", "_index")
    if isinstance(idx_name, (bytes, np.bytes_)):
        idx_name = idx_name.decode("utf-8", errors="replace")
    legacy_cats = group["__categories"] if "__categories" in group else None
    col_order = group.attrs.get("column-order", None)
    if col_order is not None:
        cols = [c.decode("utf-8", errors="replace") if isinstance(c, (bytes, np.bytes_)) else str(c) for c in col_order]
    else:
        cols = [k for k in group.keys() if k not in (idx_name, "__categories")]
    df = pd.DataFrame({c: read_h5_column(group, c, legacy_cats) for c in cols if c in group})
    if idx_name in group:
        df.index = pd.Index(decode_bytes_array(group[idx_name][:]), name=str(idx_name))
    return df


def stream_h5ad_pseudobulk(
    h5_path: Path,
    target_gene_ids: list[str],
    group_col: str,
    exclude_states: tuple[str, ...] = ("stripped_nuclei", "Doublet", "DDC1", "DDC2"),
    chunk_size: int = 20000,
) -> tuple[pd.DataFrame, pd.Series]:
    gene_to_out = {g: i for i, g in enumerate(target_gene_ids)}
    with h5py.File(h5_path, "r") as f:
        obs = read_h5_dataframe(f["obs"])
        var_grp = f["raw/var"] if "raw/var" in f else f["var"]
        var = read_h5_dataframe(var_grp)
        x_grp = f["raw/X"] if "raw/X" in f else f["X"]

        var_ids = [str(g).split(".")[0] for g in var.index.astype(str)]
        src_idx = [i for i, gid in enumerate(var_ids) if gid in gene_to_out]
        dst_idx = [gene_to_out[var_ids[i]] for i in src_idx]
        proj = sp.csc_matrix(
            (np.ones(len(src_idx), dtype=np.float64), (src_idx, dst_idx)),
            shape=(len(var_ids), len(target_gene_ids)),
        )

        valid = ~obs[group_col].astype(str).isin(exclude_states)
        grp_series = obs[group_col].astype(str)
        uniq_groups = sorted(grp_series[valid].unique())
        g_to_row = {g: i for i, g in enumerate(uniq_groups)}
        row_codes = grp_series.map(g_to_row).fillna(-1).to_numpy(dtype=np.int32)

        sums = np.zeros((len(uniq_groups), len(target_gene_ids)), dtype=np.float64)
        lib_totals = np.zeros(len(uniq_groups), dtype=np.float64)

        n_cells, n_vars = len(obs), len(var_ids)
        indptr = x_grp["indptr"]
        indices = x_grp["indices"]
        data = x_grp["data"]
        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            c_mask = valid.iloc[start:end].to_numpy()
            if not c_mask.any():
                continue
            p0, p1 = int(indptr[start]), int(indptr[end])
            sub_ptr = indptr[start : end + 1] - p0
            sub_mat = sp.csr_matrix(
                (data[p0:p1].astype(np.float64), indices[p0:p1], sub_ptr),
                shape=(end - start, n_vars),
            )[c_mask]
            cell_totals = np.asarray(sub_mat.sum(axis=1)).ravel()
            projected = sub_mat @ proj
            codes_c = row_codes[start:end][c_mask]
            ind_mat = sp.csr_matrix(
                (np.ones(len(codes_c), dtype=np.float64), (codes_c, np.arange(len(codes_c)))),
                shape=(len(uniq_groups), len(codes_c)),
            )
            sums += (ind_mat @ projected).toarray()
            np.add.at(lib_totals, codes_c, cell_totals)

    cpm = np.divide(sums, np.maximum(lib_totals[:, None], 1.0)) * 1e6
    log2_cpm = np.log2(cpm + 1.0)
    return pd.DataFrame(log2_cpm, index=uniq_groups, columns=target_gene_ids), pd.Series(lib_totals, index=uniq_groups)


def compute_lineage_polarity_and_tau(state_expr: pd.DataFrame) -> pd.DataFrame:
    row_max = state_expr.max(axis=1)
    tau = pd.Series(np.nan, index=state_expr.index, dtype=float)
    valid = row_max > 0
    normed = state_expr.loc[valid].div(row_max.loc[valid], axis=0)
    tau.loc[valid] = (1.0 - normed).sum(axis=1) / max(state_expr.shape[1] - 1, 1)
    out = pd.DataFrame({"sc_tau": tau, "sc_ubiquity": 1.0 - tau}, index=state_expr.index)
    if {"LumHR", "LumSec"}.issubset(state_expr.columns):
        out["lumhr_minus_lumsec"] = state_expr["LumHR"] - state_expr["LumSec"]
    if {"LumSec_Prol", "LumSec_nonProl"}.issubset(state_expr.columns):
        out["lumprol_minus_nonprol"] = state_expr["LumSec_Prol"] - state_expr["LumSec_nonProl"]
    return out


def donor_clr_composition(
    comp_df: pd.DataFrame,
    carrier_col: str = "brca_status",
    exclude_sorted: bool = True,
) -> pd.DataFrame:
    work = comp_df.copy()
    if exclude_sorted and "is_lasp_sorted" in work.columns:
        work = work[~work["is_lasp_sorted"].astype(bool)].copy()
    work["carrier_group"] = work[carrier_col].astype(str).replace({"clinically_assumed_WT": "WT"})
    lineages = ["Basal", "LumSec", "LumHR"]
    props = work[lineages].astype(float) + 1e-6
    props = props.div(props.sum(axis=1), axis=0)
    log_p = np.log(props)
    clr = log_p.sub(log_p.mean(axis=1), axis=0)

    rows = []
    wt_mask = work["carrier_group"] == "WT"
    for grp in ("BRCA1", "BRCA2"):
        g_mask = work["carrier_group"] == grp
        if g_mask.sum() < 3 or wt_mask.sum() < 3:
            continue
        for lin in lineages:
            _, p_u = mannwhitneyu(clr.loc[g_mask, lin], clr.loc[wt_mask, lin], alternative="two-sided")
            rows.append({
                "carrier_group": grp,
                "lineage": lin,
                "n_carriers": int(g_mask.sum()),
                "n_wt": int(wt_mask.sum()),
                "clr_diff_vs_wt": float(clr.loc[g_mask, lin].mean() - clr.loc[wt_mask, lin].mean()),
                "mwu_p": float(p_u),
            })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr"] = multipletests(out["mwu_p"], method="fdr_bh")[1]
    return out


def within_state_carrier_de(
    expr_mat: pd.DataFrame,
    meta_df: pd.DataFrame,
    covar_cols: tuple[str, ...] = ("age_z", "parity", "log1p_n_cells", "frac_lasp_sorted"),
) -> pd.DataFrame:
    common = expr_mat.index.intersection(meta_df.index)
    Y = expr_mat.loc[common].to_numpy(dtype=float)
    M = meta_df.loc[common].copy()
    use_covs = [c for c in covar_cols if c in M.columns]
    design_cols = ["is_BRCA1", "is_BRCA2"] + use_covs
    ok = M[design_cols].notna().all(axis=1).to_numpy()
    Y = Y[ok]
    M = M.iloc[ok]

    X = np.column_stack([np.ones(len(M)), M[design_cols].to_numpy(dtype=float)])
    xtx_inv = np.linalg.pinv(X.T @ X)
    betas = xtx_inv @ (X.T @ Y)
    resid = Y - X @ betas
    df_res = max(len(M) - X.shape[1], 1)
    sigma2 = np.sum(resid ** 2, axis=0) / df_res
    se_b1 = np.sqrt(np.maximum(sigma2 * xtx_inv[1, 1], 1e-18))
    p_b1 = 2.0 * student_t.sf(np.abs(betas[1] / se_b1), df=df_res)

    out = pd.DataFrame({
        "gene": expr_mat.columns.astype(str),
        "beta_brca1": betas[1],
        "se_brca1": se_b1,
        "p_brca1": p_b1,
        "n_donors": len(M),
    })
    out["q_gw"] = multipletests(out["p_brca1"].fillna(1.0), method="fdr_bh")[1]
    return out


def test_hpa_nuclear_exclusivity(df: pd.DataFrame) -> dict[str, float]:
    sub = df.dropna(subset=["gmm_archetype", "hpa_subcell_class"]).copy()
    hr_mask = sub["gmm_archetype"].astype(str).str.contains("HR")
    nuc_excl = sub["hpa_subcell_class"].astype(str) == "Nuc-Excl"
    tab = [
        [int((hr_mask & nuc_excl).sum()), int((hr_mask & ~nuc_excl).sum())],
        [int((~hr_mask & nuc_excl).sum()), int((~hr_mask & ~nuc_excl).sum())],
    ]
    or_val, p_val = fisher_exact(tab, alternative="two-sided")
    return {"n_annotated": len(sub), "or_nuc_excl": float(or_val), "fisher_p": float(p_val)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HBCA sparse pseudobulk streaming, donor CLR composition, and BRCA1/2 DE.")
    parser.add_argument("--h5ad", type=Path, help="Optional CZI CELLxGENE .h5ad file to stream chunkwise.")
    parser.add_argument("--master", type=Path, required=True, help="Master gene table providing target Ensembl IDs and archetypes.")
    parser.add_argument("--donor-comp", type=Path, help="Optional unsorted donor cell composition TSV.")
    parser.add_argument("--state-expr", type=Path, help="Optional donor x gene within-state log2(CPM+1) TSV.")
    parser.add_argument("--donor-meta", type=Path, help="Optional donor covariate metadata TSV.")
    parser.add_argument("--group-col", type=str, default="cell_type", help="Metadata column grouping cell states in .h5ad.")
    parser.add_argument("--chunk-size", type=int, default=20000, help="Cells per sparse streaming chunk.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/hbca"), help="Output directory.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(args.master, sep="\t", low_memory=False)

    if args.h5ad and args.h5ad.exists() and "gene_id" in master.columns:
        expr_pb, libs = stream_h5ad_pseudobulk(
            args.h5ad,
            master["gene_id"].astype(str).tolist(),
            group_col=args.group_col,
            chunk_size=args.chunk_size,
        )
        expr_pb.T.to_csv(args.output_dir / "hbca_state_pseudobulk_log2cpm.tsv", sep="\t")
        libs.to_csv(args.output_dir / "hbca_group_umi_totals.tsv", sep="\t")

    if args.donor_comp and args.donor_comp.exists():
        clr_res = donor_clr_composition(pd.read_csv(args.donor_comp, sep="\t"))
        clr_res.to_csv(args.output_dir / "reed_unsorted_clr_composition.tsv", sep="\t", index=False)

    if args.state_expr and args.donor_meta and args.state_expr.exists() and args.donor_meta.exists():
        de_df = within_state_carrier_de(
            pd.read_csv(args.state_expr, sep="\t", index_col=0),
            pd.read_csv(args.donor_meta, sep="\t", index_col=0),
        )
        de_df.to_csv(args.output_dir / "within_state_brca1_de.tsv", sep="\t", index=False)

    if {"gmm_archetype", "hpa_subcell_class"}.issubset(master.columns):
        hpa_res = test_hpa_nuclear_exclusivity(master)
        pd.DataFrame([hpa_res]).to_csv(args.output_dir / "hpa_nuclear_exclusivity_test.tsv", sep="\t", index=False)

    print(f"Saved HBCA single-cell and HPA proteomics results to {args.output_dir}")


if __name__ == "__main__":
    main()

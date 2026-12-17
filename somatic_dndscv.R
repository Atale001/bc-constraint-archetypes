#!/usr/bin/env Rscript
# Somatic positive selection (dNdScv across TCGA-BRCA, PanCanAtlas MC3, and METABRIC)
# alongside COSMIC v3.4 GRCh37 SBS96 reference export and MSK-IMPACT FGA summarization.

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) {
  hit <- which(args == flag)
  if (length(hit) > 0 && hit[1] < length(args)) return(args[hit[1] + 1])
  default
}

data_dir <- get_arg("--data-dir", Sys.getenv("GENE_BURDEN_ROOT", unset = "."))
out_dir <- get_arg("--out-dir", file.path(data_dir, "results/dndscv"))
rlib <- get_arg("--rlib", Sys.getenv("R_LIBS_USER_LOCAL", unset = ""))
if (nzchar(rlib)) .libPaths(c(rlib, .libPaths()))

suppressPackageStartupMessages({
  library(dndscv)
  library(data.table)
})

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

read_cbioportal_tsv <- function(path) {
  lines <- readLines(path, warn = FALSE, encoding = "UTF-8")
  keep <- lines[!startsWith(lines, "#")]
  if (length(keep) < 2) stop("Empty cBioPortal file: ", path)
  fread(text = paste(keep, collapse = "\n"), sep = "\t", data.table = TRUE, fill = TRUE, quote = "")
}

summarize_fga <- function(dt, scope_label) {
  sub_p <- dt[pathogenic == TRUE & !is.na(Hugo_Symbol) & Hugo_Symbol != "" & !is.na(fga)]
  dt_all <- sub_p[, .(scope = scope_label, stratum = "Overall_Pathogenic", n_fga = .N,
                      fga_mean = mean(fga), fga_med = median(fga)), by = .(gene = Hugo_Symbol)]
  dt_bi <- sub_p[zygosity %in% c("Biallelic", "Loss_of_WT", "Biallelic_Loss_of_WT", "Homozygous") |
                 grepl("bi|loss_of_wt|hom", zygosity, ignore.case = TRUE),
                 .(scope = scope_label, stratum = "Biallelic_Flagged", n_fga = .N,
                   fga_mean = mean(fga), fga_med = median(fga)), by = .(gene = Hugo_Symbol)]
  base_dt <- dt[pathogenic == FALSE & !is.na(fga)]
  base_row <- data.table(gene = "__SPORADIC_BASELINE__", scope = scope_label,
                         stratum = "Sporadic_NonPathogenic", n_fga = nrow(base_dt),
                         fga_mean = mean(base_dt$fga), fga_med = median(base_dt$fga))
  rbindlist(list(dt_all, dt_bi, base_row), use.names = TRUE, fill = TRUE)
}

prep_dndscv_muts <- function(dt, sample_col = "Tumor_Sample_Barcode", chr_col = "Chromosome",
                             pos_col = "Start_Position", ref_col = "Reference_Allele",
                             alt_col = "Tumor_Seq_Allele2") {
  out <- data.table(
    sampleID = as.character(dt[[sample_col]]),
    chr = gsub("^chr", "", as.character(dt[[chr_col]]), ignore.case = TRUE),
    pos = suppressWarnings(as.integer(dt[[pos_col]])),
    ref = toupper(as.character(dt[[ref_col]])),
    mut = toupper(as.character(dt[[alt_col]]))
  )
  out <- out[chr %in% c(as.character(1:22), "X", "Y") & !is.na(pos) & pos > 0]
  out <- out[!is.na(ref) & !is.na(mut) & ref != "" & mut != "" & ref != mut]
  out <- out[!grepl("[^ACGT\\-]", ref) & !grepl("[^ACGT\\-]", mut)]
  as.data.frame(unique(out))
}

run_dndscv_safe <- function(mut_df, out_path, label, gene_list = NULL, max_coding = 3000) {
  if (is.null(gene_list)) {
    res <- dndscv(mut_df, refdb = "hg19", cv = "hg19",
                  max_muts_per_gene_per_sample = 3, max_coding_muts_per_sample = max_coding, outmats = FALSE)
  } else {
    res <- dndscv(mut_df, refdb = "hg19", cv = "hg19", gene_list = gene_list,
                  max_muts_per_gene_per_sample = 3, max_coding_muts_per_sample = max_coding, outmats = FALSE)
  }
  sc <- as.data.table(res$sel_cv)[order(qglobal_cv, pglobal_cv)]
  fwrite(sc, out_path, sep = "\t")
  cat(sprintf("[dndscv] %s: %d samples | genes=%d | qglobal<0.05=%d\n",
              label, length(unique(mut_df$sampleID)), nrow(sc), sum(sc$qglobal_cv < 0.05, na.rm = TRUE)))
  sc
}

# Export MSK-IMPACT FGA summary and COSMIC v3.4 GRCh37 SBS96 matrix if supplied
rdata_path <- file.path(data_dir, "srinivasan2021_supp_data.Rdata")
if (file.exists(rdata_path)) {
  load(rdata_path)
  fig2_df <- as.data.table(as.data.frame(figure2_data))
  fga_out <- rbindlist(list(
    summarize_fga(fig2_df[grepl("Breast", cancer_type, ignore.case = TRUE)], "Breast_Cancer"),
    summarize_fga(fig2_df, "Pan_Cancer")
  ), use.names = TRUE, fill = TRUE)
  fwrite(fga_out, file.path(out_dir, "srinivasan2021_fga_summary.tsv"), sep = "\t")
}
if (requireNamespace("cosmicsig", quietly = TRUE)) {
  sig_mat <- cosmicsig::COSMIC_v3.4$signature$GRCh37$SBS96
  fwrite(data.table(Type4 = rownames(sig_mat), as.data.table(sig_mat)),
         file.path(out_dir, "cosmic_v34_sbs96_grch37.tsv"), sep = "\t")
}

data("refcds_hg19", package = "dndscv")
refcds_genes <- vapply(RefCDS, function(x) x$gene_name, character(1))

# TCGA-BRCA (All / Basal-like / Luminal A+B)
brca_mut_path <- file.path(data_dir, "tcga_brca/data_mutations.txt")
if (file.exists(brca_mut_path)) {
  tcga_mut <- read_cbioportal_tsv(brca_mut_path)
  tcga_samp <- read_cbioportal_tsv(file.path(data_dir, "tcga_brca/data_clinical_sample.txt"))
  tcga_pat <- read_cbioportal_tsv(file.path(data_dir, "tcga_brca/data_clinical_patient.txt"))
  tcga_samp <- merge(tcga_samp, tcga_pat[, .(PATIENT_ID, SUBTYPE)], by = "PATIENT_ID", all.x = TRUE)
  tcga_samp <- tcga_samp[!duplicated(PATIENT_ID)]
  tcga_samp[, sampleID := as.character(SAMPLE_ID)]
  m_brca <- prep_dndscv_muts(tcga_mut[as.character(Tumor_Sample_Barcode) %in% tcga_samp$sampleID])
  run_dndscv_safe(m_brca, file.path(out_dir, "dndscv_tcga_brca_all.tsv"), "TCGA-BRCA All")
  run_dndscv_safe(m_brca[m_brca$sampleID %in% tcga_samp[SUBTYPE == "BRCA_Basal"]$sampleID, ],
                  file.path(out_dir, "dndscv_tcga_brca_basal.tsv"), "TCGA-BRCA Basal")
  run_dndscv_safe(m_brca[m_brca$sampleID %in% tcga_samp[SUBTYPE %in% c("BRCA_LumA", "BRCA_LumB")]$sampleID, ],
                  file.path(out_dir, "dndscv_tcga_brca_luminal.tsv"), "TCGA-BRCA Luminal")
}

# TCGA PanCanAtlas MC3 (primary tumor barcodes 01/03/09, one barcode per patient)
mc3_path <- file.path(data_dir, "tcga_mc3/mc3.v0.2.8.PUBLIC.maf.gz")
if (file.exists(mc3_path)) {
  mc3_raw <- fread(mc3_path, select = c("Tumor_Sample_Barcode", "Chromosome", "Start_Position",
                                        "Reference_Allele", "Tumor_Seq_Allele2", "FILTER"),
                   data.table = TRUE, showProgress = FALSE)
  mc3_raw <- mc3_raw[FILTER == "PASS"]
  mc3_raw[, patient12 := substr(Tumor_Sample_Barcode, 1, 12)]
  mc3_raw <- mc3_raw[substr(Tumor_Sample_Barcode, 14, 15) %in% c("01", "03", "09")]
  keep_bar <- mc3_raw[, .(keep_bar = sort(unique(Tumor_Sample_Barcode))[1]), by = patient12]
  mc3_raw <- mc3_raw[Tumor_Sample_Barcode %in% keep_bar$keep_bar]
  run_dndscv_safe(prep_dndscv_muts(mc3_raw), file.path(out_dir, "dndscv_tcga_pancan_all.tsv"), "TCGA PanCan MC3")
}

# METABRIC targeted-panel validation (calibrated only when >= 100 silent mutations are present)
mb_path <- file.path(data_dir, "metabric/data_mutations.txt")
if (file.exists(mb_path)) {
  mb_mut <- read_cbioportal_tsv(mb_path)
  n_silent <- sum(mb_mut$Variant_Classification == "Silent", na.rm = TRUE)
  if (n_silent >= 100) {
    panel_genes <- intersect(unique(as.character(mb_mut$Hugo_Symbol)), refcds_genes)
    run_dndscv_safe(prep_dndscv_muts(mb_mut), file.path(out_dir, "dndscv_metabric_all.tsv"),
                    "METABRIC Panel", gene_list = panel_genes)
  }
}

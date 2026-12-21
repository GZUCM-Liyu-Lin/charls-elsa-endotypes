suppressPackageStartupMessages({
  library(survival)
})
options(warn = 1)

args <- commandArgs(trailingOnly = TRUE)
in_dir <- args[1]
out_dir <- args[2]

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

extract_model_summary <- function(fit, model_id, cohort, family, spec, timefix_flag, n_clust) {
  b <- coef(fit)
  V <- vcov(fit)
  pnames <- c("P2", "P3", "P4")
  bp <- b[pnames]
  Vp <- V[pnames, pnames, drop = FALSE]
  se_p <- sqrt(diag(Vp))
  z_p <- bp / se_p
  pv_p <- 2 * pnorm(-abs(z_p))
  wald3 <- as.numeric(t(bp) %*% solve(Vp, bp))
  p_wald3 <- pchisq(wald3, df = 3, lower.tail = FALSE)

  data.frame(
    model_id = model_id,
    cohort = cohort,
    family = family,
    model_spec = spec,
    timefix = timefix_flag,
    n = fit$n,
    events = fit$nevent,
    n_clusters = n_clust,
    loglik = fit$loglik[2],
    iter = fit$iter,
    P2_beta = bp["P2"], P2_se = se_p["P2"], P2_hr = exp(bp["P2"]),
    P2_lo = exp(bp["P2"] - 1.959963984540054 * se_p["P2"]),
    P2_hi = exp(bp["P2"] + 1.959963984540054 * se_p["P2"]),
    P2_p = pv_p["P2"],
    P3_beta = bp["P3"], P3_se = se_p["P3"], P3_hr = exp(bp["P3"]),
    P3_lo = exp(bp["P3"] - 1.959963984540054 * se_p["P3"]),
    P3_hi = exp(bp["P3"] + 1.959963984540054 * se_p["P3"]),
    P3_p = pv_p["P3"],
    P4_beta = bp["P4"], P4_se = se_p["P4"], P4_hr = exp(bp["P4"]),
    P4_lo = exp(bp["P4"] - 1.959963984540054 * se_p["P4"]),
    P4_hi = exp(bp["P4"] + 1.959963984540054 * se_p["P4"]),
    P4_p = pv_p["P4"],
    wald_3df_chi2 = wald3,
    wald_3df_p = p_wald3,
    stringsAsFactors = FALSE
  )
}

extract_zph <- function(fit, model_id, cohort, family, spec, mode_label) {
  res_out <- tryCatch({
    z_t <- cox.zph(fit, transform = "rank", terms = TRUE)
    z_f <- cox.zph(fit, transform = "rank", terms = FALSE)
    df_t <- as.data.frame(z_t$table)
    df_t$term <- rownames(df_t)
    df_t$zph_level <- "grouped_terms"
    df_f <- as.data.frame(z_f$table)
    df_f$term <- rownames(df_f)
    df_f$zph_level <- "individual_dummies"
    out <- rbind(df_t, df_f)
    out$model_id <- model_id
    out$cohort <- cohort
    out$family <- family
    out$model_spec <- spec
    out$zph_mode <- mode_label
    out$zph_note <- "OK"
    rownames(out) <- NULL
    out[, c("model_id", "cohort", "family", "model_spec", "zph_mode", "zph_level", "term", "chisq", "df", "p", "zph_note")]
  }, error = function(e) {
    data.frame(
      model_id = model_id, cohort = cohort, family = family, model_spec = spec,
      zph_mode = mode_label, zph_level = "ERROR", term = "SINGULAR_IMAT",
      chisq = NA_real_, df = NA_real_, p = NA_real_,
      zph_note = paste0("cox.zph failed: ", conditionMessage(e)),
      stringsAsFactors = FALSE
    )
  })
  res_out
}

manifest <- read.csv(file.path(in_dir, "r_verify_manifest.csv"), stringsAsFactors = FALSE)

sum_list <- list()
ties_list <- list()
zph_list <- list()
remed_list <- list()

for (i in seq_len(nrow(manifest))) {
  row <- manifest[i, ]
  df <- read.csv(file.path(in_dir, row$filename), stringsAsFactors = FALSE)
  covs <- if (nzchar(row$covs)) strsplit(row$covs, ";")[[1]] else character(0)
  n_cl <- length(unique(df$cluster_id))

  if (row$model_spec %in% c("Model3_Primary")) {
    sv_raw <- Surv(df$time, df$ev)
    sv_aeq <- aeqSurv(sv_raw)
    t_raw <- sv_raw[, 1]
    t_aeq <- sv_aeq[, 1]
    n_changed <- sum(t_raw != t_aeq)
    n_ev_changed <- sum((t_raw != t_aeq) & (df$ev == 1))
    u_raw <- length(unique(t_raw))
    u_aeq <- length(unique(t_aeq))
    u_ev_raw <- length(unique(t_raw[df$ev == 1]))
    u_ev_aeq <- length(unique(t_aeq[df$ev == 1]))
    ue <- sort(unique(t_raw[df$ev == 1]))
    d_ue <- diff(ue)
    n_near_1e8 <- sum(d_ue < 1e-8)
    n_near_1e4 <- sum(d_ue < 1e-4)
    ties_list[[length(ties_list) + 1]] <- data.frame(
      model_id = row$model_id, cohort = row$cohort, family = row$family,
      n = nrow(df), events = sum(df$ev),
      unique_times_raw = u_raw, unique_times_aeqSurv = u_aeq,
      unique_event_times_raw = u_ev_raw, unique_event_times_aeqSurv = u_ev_aeq,
      obs_time_snapped_by_aeqSurv = n_changed,
      event_obs_snapped_by_aeqSurv = n_ev_changed,
      min_gap_unique_ev_times = min(d_ue),
      pairs_gap_lt_1e8 = n_near_1e8,
      pairs_gap_lt_1e4 = n_near_1e4,
      stringsAsFactors = FALSE
    )
  }

  rhs_terms <- c("P2", "P3", "P4", covs)
  if (nzchar(row$strata_col)) {
    rhs_str <- paste0(paste(rhs_terms, collapse = " + "), " + strata(", row$strata_col, ")")
  } else {
    rhs_str <- paste(rhs_terms, collapse = " + ")
  }
  fml <- as.formula(paste("Surv(time, ev) ~", rhs_str))

  for (tf in c(TRUE, FALSE)) {
    fit <- coxph(
      fml, data = df, ties = "efron",
      cluster = cluster_id, robust = TRUE,
      control = coxph.control(timefix = tf, iter.max = 100, eps = 1e-9)
    )
    sum_list[[length(sum_list) + 1]] <- extract_model_summary(
      fit, row$model_id, row$cohort, row$family, row$model_spec, tf, n_cl
    )

    if (!tf || row$model_spec %in% c("Model3_Primary", "Model3_Stratified_Start4")) {
      tf_tag <- ifelse(tf, "tfTRUE", "tfFALSE")
      V <- vcov(fit)
      write.csv(V, file.path(out_dir, paste0("vcov_", row$model_id, "_", tf_tag, ".csv")), row.names = TRUE)
      cdf <- data.frame(term = names(coef(fit)), beta = as.numeric(coef(fit)), se = sqrt(diag(V)))
      write.csv(cdf, file.path(out_dir, paste0("coef_", row$model_id, "_", tf_tag, ".csv")), row.names = FALSE)
    }
  }

  if (row$run_zph == 1) {
    df_fac <- df
    df_fac$profile_fac <- factor(df_fac$profile, levels = c(1, 2, 3, 4))
    if ("edu_cat" %in% names(df_fac)) df_fac$edu_fac <- factor(df_fac$edu_cat)
    if ("start4" %in% names(df_fac)) df_fac$start4_fac <- factor(df_fac$start4, levels = c("1_0CMD", "2_DM_only", "3_Heart_only", "4_Stroke_only"))

    base_covs <- covs
    base_covs <- base_covs[!(base_covs %in% c("edu_2", "edu_3", "st4_dm", "st4_heart", "st4_stroke"))]
    fac_rhs <- c("profile_fac")
    if ("edu_2" %in% covs || "edu_3" %in% covs) fac_rhs <- c(fac_rhs, "edu_fac")
    fac_rhs <- c(fac_rhs, base_covs)
    if ("st4_dm" %in% covs || "st4_heart" %in% covs || "st4_stroke" %in% covs) fac_rhs <- c(fac_rhs, "start4_fac")
    if (nzchar(row$strata_col)) fac_rhs <- c(fac_rhs, paste0("strata(", row$strata_col, ")"))
    fml_fac <- as.formula(paste("Surv(time, ev) ~", paste(fac_rhs, collapse = " + ")))

    fit_zph_tf <- coxph(fml_fac, data = df_fac, ties = "efron", control = coxph.control(timefix = TRUE, eps = 1e-9))
    zph_list[[length(zph_list) + 1]] <- extract_zph(fit_zph_tf, row$model_id, row$cohort, row$family, row$model_spec, "timefix_TRUE")

    fit_zph_ff <- coxph(fml_fac, data = df_fac, ties = "efron", control = coxph.control(timefix = FALSE, eps = 1e-9))
    zph_list[[length(zph_list) + 1]] <- extract_zph(fit_zph_ff, row$model_id, row$cohort, row$family, row$model_spec, "timefix_FALSE")

    df_fac_aeq <- df_fac
    df_fac_aeq$time <- aeqSurv(Surv(df_fac$time, df_fac$ev))[, 1]

    if (row$model_spec == "Model3_Primary" && row$family %in% c("1_Primary_RawSkip_2Med", "2_Companion_HCHARLS_2Med", "2_Companion_ItemFix_2Med")) {
      run_remed <- function(remed_name, fml_r, data_r, split_note = "none", check_zph = TRUE) {
        environment(fml_r) <- environment()
        fr_cl <- coxph(fml_r, data = data_r, ties = "efron", cluster = cluster_id, robust = TRUE,
                       model = TRUE, x = TRUE,
                       control = coxph.control(timefix = TRUE, iter.max = 100, eps = 1e-9))
        b <- coef(fr_cl); V <- vcov(fr_cl)
        pnames <- c("profile_fac2", "profile_fac3", "profile_fac4")
        bp <- b[pnames]; Vp <- V[pnames, pnames, drop = FALSE]; se <- sqrt(diag(Vp))
        w3 <- as.numeric(t(bp) %*% solve(Vp, bp))
        pw3 <- pchisq(w3, df = 3, lower.tail = FALSE)
        pv <- 2 * pnorm(-abs(bp / se))

        z_prof_p <- NA; z_glob_p <- NA; z_glob_df <- NA; z_min_cov_p <- NA; z_min_cov_name <- ""
        if (check_zph) {
          fr_nc <- coxph(fml_r, data = data_r, ties = "efron", model = TRUE, x = TRUE,
                         control = coxph.control(timefix = TRUE, eps = 1e-9))
          zt <- cox.zph(fr_nc, transform = "rank", terms = TRUE)$table
          if ("profile_fac" %in% rownames(zt)) z_prof_p <- zt["profile_fac", "p"]
          if ("GLOBAL" %in% rownames(zt)) {
            z_glob_p <- zt["GLOBAL", "p"]
            z_glob_df <- zt["GLOBAL", "df"]
          }
          cov_rows <- setdiff(rownames(zt), c("profile_fac", "GLOBAL"))
          if (length(cov_rows) > 0) {
            idx_m <- which.min(zt[cov_rows, "p"])
            z_min_cov_p <- zt[cov_rows[idx_m], "p"]
            z_min_cov_name <- cov_rows[idx_m]
          }
        }
        remed_list[[length(remed_list) + 1]] <<- data.frame(
          cohort = row$cohort, family = row$family, remediation_model = remed_name,
          time_split_note = split_note,
          n_subj = nrow(df_fac), events = sum(df_fac$ev),
          P2_hr = exp(bp[1]), P2_lo = exp(bp[1] - 1.959964 * se[1]), P2_hi = exp(bp[1] + 1.959964 * se[1]), P2_p = pv[1],
          P3_hr = exp(bp[2]), P3_lo = exp(bp[2] - 1.959964 * se[2]), P3_hi = exp(bp[2] + 1.959964 * se[2]), P3_p = pv[2],
          P4_hr = exp(bp[3]), P4_lo = exp(bp[3] - 1.959964 * se[3]), P4_hi = exp(bp[3] + 1.959964 * se[3]), P4_p = pv[3],
          wald_3df_chi2 = w3, wald_3df_p = pw3,
          zph_profile_3df_p = z_prof_p, zph_global_df = z_glob_df, zph_global_p = z_glob_p,
          zph_min_other_cov = z_min_cov_name, zph_min_other_cov_p = z_min_cov_p,
          stringsAsFactors = FALSE
        )
      }

      run_remed("01_Base_M3_Start4_Dummy", fml_fac, df_fac)

      rhs_s4 <- c(setdiff(fac_rhs, "start4_fac"), "strata(start4_fac)")
      run_remed("02_Strata_Start4", as.formula(paste("Surv(time, ev) ~", paste(rhs_s4, collapse = " + "))), df_fac)

      if (row$cohort == "ELSA") {
        rhs_dr <- c(setdiff(fac_rhs, "drink_cur"), "strata(drink_cur)")
        run_remed("03_Strata_Drink", as.formula(paste("Surv(time, ev) ~", paste(rhs_dr, collapse = " + "))), df_fac)

        rhs_s4dr <- c(setdiff(fac_rhs, c("start4_fac", "drink_cur")), "strata(start4_fac, drink_cur)")
        run_remed("04_Strata_Start4_and_Drink", as.formula(paste("Surv(time, ev) ~", paste(rhs_s4dr, collapse = " + "))), df_fac)

        df_sp <- survSplit(Surv(time, ev) ~ ., data = df_fac_aeq, cut = c(5.0), episode = "tgroup")
        df_sp$t_gt5 <- as.numeric(df_sp$tgroup == 2)
        df_sp$drink_x_gt5 <- df_sp$drink_cur * df_sp$t_gt5
        rhs_t1 <- c(fac_rhs, "drink_x_gt5")
        run_remed("05_Base_plus_Drink_x_gt5y", as.formula(paste("Surv(tstart, time, ev) ~", paste(rhs_t1, collapse = " + "))),
                  df_sp, split_note = "survSplit cut=5.0y", check_zph = TRUE)
        rhs_t2 <- c(setdiff(fac_rhs, "start4_fac"), "drink_x_gt5", "strata(start4_fac)")
        run_remed("06_Strata_Start4_plus_Drink_x_gt5y", as.formula(paste("Surv(tstart, time, ev) ~", paste(rhs_t2, collapse = " + "))),
                  df_sp, split_note = "survSplit cut=5.0y", check_zph = TRUE)

        df_sp3 <- survSplit(Surv(time, ev) ~ ., data = df_fac_aeq, cut = c(3.0, 7.0), episode = "tgroup")
        df_sp3$drink_x_p2 <- df_sp3$drink_cur * as.numeric(df_sp3$tgroup == 2)
        df_sp3$drink_x_p3 <- df_sp3$drink_cur * as.numeric(df_sp3$tgroup == 3)
        rhs_t3 <- c(setdiff(fac_rhs, "start4_fac"), "drink_x_p2", "drink_x_p3", "strata(start4_fac)")
        run_remed("07_Strata_Start4_plus_Drink_3period", as.formula(paste("Surv(tstart, time, ev) ~", paste(rhs_t3, collapse = " + "))),
                  df_sp3, split_note = "survSplit cuts=3,7y", check_zph = TRUE)

        zt_s4dr <- cox.zph(coxph(as.formula(paste("Surv(time, ev) ~", paste(rhs_s4dr, collapse = " + "))),
                                 data = df_fac, ties = "efron"), transform = "rank", terms = TRUE)$table
        other_viol <- setdiff(rownames(zt_s4dr)[zt_s4dr[, "p"] < 0.05], c("profile_fac", "GLOBAL"))
        if (length(other_viol) > 0) {
          cat("ELSA additional PH<0.05 covariates after strata(start4,drink):", paste(other_viol, collapse = ","), "\n")
          for (ov in other_viol) {
            if (ov %in% c("female", "edu_fac", "marry_status", "smoke_cur", "dyslip_new_harm", "med_htn_rawgate_strict", "med_lipid_rawgate_strict", "med_htn_itemfix_strict", "med_lipid_itemfix_strict")) {
              rhs_ov <- c(setdiff(fac_rhs, c("start4_fac", "drink_cur", ov)), paste0("strata(start4_fac, drink_cur, ", ov, ")"))
              run_remed(paste0("08_Strata_Start4_Drink_and_", ov), as.formula(paste("Surv(time, ev) ~", paste(rhs_ov, collapse = " + "))), df_fac)
            } else {
              df_sp[[paste0(ov, "_x_gt5")]] <- df_sp[[ov]] * df_sp$t_gt5
              rhs_ov <- c(setdiff(fac_rhs, c("start4_fac", "drink_cur")), paste0(ov, "_x_gt5"), "strata(start4_fac, drink_cur)")
              run_remed(paste0("08_Strata_Start4_Drink_plus_", ov, "_x_gt5y"), as.formula(paste("Surv(tstart, time, ev) ~", paste(rhs_ov, collapse = " + "))),
                        df_sp, split_note = "survSplit cut=5.0y", check_zph = TRUE)
            }
          }
        }
      } else if (row$cohort == "CHARLS") {
        rhs_ed <- c(setdiff(fac_rhs, "edu_fac"), "strata(edu_fac)")
        run_remed("03_Strata_Edu", as.formula(paste("Surv(time, ev) ~", paste(rhs_ed, collapse = " + "))), df_fac)

        rhs_s4ed <- c(setdiff(fac_rhs, c("start4_fac", "edu_fac")), "strata(start4_fac, edu_fac)")
        run_remed("04_Strata_Start4_and_Edu", as.formula(paste("Surv(time, ev) ~", paste(rhs_s4ed, collapse = " + "))), df_fac)

        df_sp <- survSplit(Surv(time, ev) ~ ., data = df_fac_aeq, cut = c(3.0), episode = "tgroup")
        df_sp$t_gt3 <- as.numeric(df_sp$tgroup == 2)
        df_sp$edu2_x_gt3 <- as.numeric(df_sp$edu_cat == 2) * df_sp$t_gt3
        df_sp$edu3_x_gt3 <- as.numeric(df_sp$edu_cat == 3) * df_sp$t_gt3
        rhs_t1 <- c(fac_rhs, "edu2_x_gt3", "edu3_x_gt3")
        run_remed("05_Base_plus_Edu_x_gt3y", as.formula(paste("Surv(tstart, time, ev) ~", paste(rhs_t1, collapse = " + "))),
                  df_sp, split_note = "survSplit cut=3.0y", check_zph = TRUE)
        rhs_t2 <- c(setdiff(fac_rhs, "start4_fac"), "edu2_x_gt3", "edu3_x_gt3", "strata(start4_fac)")
        run_remed("06_Strata_Start4_plus_Edu_x_gt3y", as.formula(paste("Surv(tstart, time, ev) ~", paste(rhs_t2, collapse = " + "))),
                  df_sp, split_note = "survSplit cut=3.0y", check_zph = TRUE)

        zt_s4ed <- cox.zph(coxph(as.formula(paste("Surv(time, ev) ~", paste(rhs_s4ed, collapse = " + "))),
                                 data = df_fac, ties = "efron"), transform = "rank", terms = TRUE)$table
        other_viol <- setdiff(rownames(zt_s4ed)[zt_s4ed[, "p"] < 0.05], c("profile_fac", "GLOBAL"))
        if (length(other_viol) > 0) {
          cat("CHARLS additional PH<0.05 covariates after strata(start4,edu):", paste(other_viol, collapse = ","), "\n")
          for (ov in other_viol) {
            if (ov %in% c("female", "rural_status", "marry_status", "smoke_cur", "drink_cur", "dyslip_harm_v2b", "dyslip_new_harm", "med_htn_raw_strict", "med_lipid_raw_strict", "med_htn_strict", "med_lipid_strict")) {
              rhs_ov <- c(setdiff(fac_rhs, c("start4_fac", "edu_fac", ov)), paste0("strata(start4_fac, edu_fac, ", ov, ")"))
              run_remed(paste0("07_Strata_Start4_Edu_and_", ov), as.formula(paste("Surv(time, ev) ~", paste(rhs_ov, collapse = " + "))), df_fac)
            } else {
              df_sp[[paste0(ov, "_x_gt3")]] <- df_sp[[ov]] * df_sp$t_gt3
              rhs_ov <- c(setdiff(fac_rhs, c("start4_fac", "edu_fac")), paste0(ov, "_x_gt3"), "strata(start4_fac, edu_fac)")
              run_remed(paste0("07_Strata_Start4_Edu_plus_", ov, "_x_gt3y"), as.formula(paste("Surv(tstart, time, ev) ~", paste(rhs_ov, collapse = " + "))),
                        df_sp, split_note = "survSplit cut=3.0y", check_zph = TRUE)
            }
          }
        }
      }
    }
  }
}

write.csv(do.call(rbind, sum_list), file.path(out_dir, "r_coxph_summaries.csv"), row.names = FALSE)
write.csv(do.call(rbind, ties_list), file.path(out_dir, "r_timefix_near_ties.csv"), row.names = FALSE)
write.csv(do.call(rbind, zph_list), file.path(out_dir, "r_coxzph_rank_all.csv"), row.names = FALSE)
write.csv(do.call(rbind, remed_list), file.path(out_dir, "r_ph_remediation_models.csv"), row.names = FALSE)
cat("R verification completed successfully!\n")

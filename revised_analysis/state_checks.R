suppressPackageStartupMessages(library(survival))
folder <- file.path(Sys.getenv("COHORT_WORK"), "pre2b", "individual_records")
out <- Sys.getenv("COHORT_STATS")
results <- list()
for(ch in c(TRUE, FALSE)) {
  pop <- if(ch) "CHARLS" else "ELSA"
  file <- if(ch) "charls_p2b_modeling_9925.csv" else "elsa_p2b_modeling_path1_3281.csv"
  d <- read.csv(file.path(folder, file), stringsAsFactors=FALSE, encoding="UTF-8")
  prefix <- if(ch) "CritA_LiveOnly_cmm" else "CritA_WinW5W6_CompDeath_cmm"
  target <- if(ch) "profile_p4" else "profile_m1_local_proj"
  state <- if(ch) "start4_CritA" else "start4_CritA_Retain_Prior"
  cluster <- if(ch) "communityID" else "hh4hhid"
  mask <- if(ch) "m3_cov_rawSkip_2med_ok" else "m3_cov_rawgate_2med_ok"
  t <- d[[paste0(prefix, "_time_mid")]]
  y <- d[[paste0(prefix, "_status_mid")]]
  covs <- if(ch) c("age","female","rural_status","marry_status","smoke_cur","drink_cur","sbp_clean","dyslip_harm_v2b","egfr_clean","med_htn_raw_strict","med_lipid_raw_strict") else c("age_core_pref","female","marry_status","smoke_cur","drink_cur","sbp_clean","dyslip_new_harm","med_htn_rawgate_strict","med_lipid_rawgate_strict")
  z <- data.frame(time=t, st=factor(y, levels=0:2,labels=c("censor","cmm","death")), p=factor(d[[target]]),starting=factor(d[[state]]), unit=d[[cluster]],educ=factor(d$edu_cat),d[,covs])
  z <- droplevels(z[complete.cases(z) & y%in%0:2 & t>0 & d[[mask]]==1 & d$cluster_unit_ok==1,])
  stopifnot(nrow(z)==(if(ch) 8358 else 2571),sum(z$st=="cmm")== (if(ch) 798 else 49),sum(z$st=="death")== (if(ch) 698 else 41))
  if(ch){
    cif6 <- function(g) {
      fit <- survfit(Surv(round(time,10),st)~1,data=g,se.fit=FALSE,timefix=FALSE)
      as.numeric(fit$pstate[findInterval(6,fit$time),2])
    }
    w <- prop.table(table(z$starting))
    res <- lapply(split(z,z$p), function(g) {
      r <- sapply(split(g,g$starting),cif6)
      stopifnot(length(r)==4,all(names(w)==names(r)))
      data.frame(profile=paste0("P",g$p[1]),n=nrow(g),unadjusted=100*cif6(g),standardized=100*as.numeric(sum(r[names(w)]*w)))
    })
    write.csv(do.call(rbind,res),file.path(out,"independent_incidence.csv"),row.names=FALSE)
  }
  for(tf in c(FALSE, TRUE)) {
    fg <- finegray(Surv(time,st)~.,data=z,etype="cmm",timefix=tf)
    model <- coxph(reformulate(c("p","starting","educ",covs),response="Surv(fgstart,fgstop,fgstatus)"),data=fg,weights=fgwt,cluster=unit,ties="efron",control=coxph.control(timefix=tf))
    estimates <- exp(cbind(HR=coef(model),confint(model)))[paste0("p",2:4),]
    results[[length(results)+1]] <- data.frame(cohort=pop,profile=paste0("P",2:4),timefix=tf,n=nrow(z),events=sum(z$st=="cmm"),deaths=sum(z$st=="death"),shr=estimates[,1],lo=estimates[,2],hi=estimates[,3])
  }
}
write.csv(do.call(rbind,results),file.path(out,"finegray_check.csv"),row.names=FALSE)

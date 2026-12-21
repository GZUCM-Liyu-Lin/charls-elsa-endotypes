suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly=TRUE)
d <- read.csv(args[1], stringsAsFactors=FALSE)
stopifnot(all(d$status %in% 0:2), all(d$time>0), !anyNA(d))
d$status <- factor(d$status, levels=0:2, labels=c("censor","CMM_Incident","Competing_Death"))
res <- lapply(split(d, d$profile), function(g) {
  f <- survfit(Surv(time,status) ~ 1, data=g, cluster=community, robust=TRUE, se.fit=TRUE, conf.type="log-log", conf.int=0.95, timefix=FALSE)
  times <- 2:6
  j <- findInterval(times,f$time)
  stopifnot(all(j>0))
  do.call(rbind,lapply(2:3, function(k) {
    data.frame(profile=paste0("P",g$profile[1]), event_type=f$states[k], time_yr=times,
               n_at_risk_t=vapply(times, function(t) sum(g$time>=t), integer(1)),
               cif_pct=100*f$pstate[j,k], ci_lo_pct=100*f$lower[j,k], ci_hi_pct=100*f$upper[j,k],
               n_communities=length(unique(g$community)))
  }))
})
write.csv(do.call(rbind,res),args[2],row.names=FALSE)

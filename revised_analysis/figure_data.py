from results import *
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

V = PLOTS / "values"
V.mkdir(parents=True, exist_ok=True)
C = ["#3B6EA5", "#2A9D8F", "#E09128", "#C84B31"]


def export(n, d, fields=None):
    if fields:
        d = d[fields.split()]
    d.to_csv(V / (n + ".csv"), index=False, encoding="utf8")


export("axes", sub("a03", stratum="Overall"), "cohort axis_1 axis_2 spearman_r")
export(
    "stability", tab("a04a"), "k boot_ari_median boot_ari_q25 boot_ari_q75 silhouette"
)
export(
    "centers",
    pd.concat([cent(x) for x in (0, 1, 3)]),
    "cohort_method profile n pct female_pct age_mean z_hgi z_rcii z_epwv z_whtr z_hgs_bmi",
)
export("similarity", tab("a08b"), "profile m3_vs_charls_cosine m3_vs_charls_pearson_r")
export(
    "agreement",
    tab("a08").iloc[:1],
    "comparison n_common ari exact_agreement_pct n_reassigned",
)
export(
    "variance", tab("a07b").iloc[:2], "component explained_var_pct cumulative_var_pct"
)
export(
    "primary",
    pd.concat([cmm(co) for co in CO]),
    "cohort profile n events py rate_1000py hr ci_lo ci_hi",
)
export(
    "incidence",
    sub("b05b", population="CHARLS_Primary*"),
    "profile event_type time_yr n_at_risk_t cif_pct ci_lo_pct ci_hi_pct",
)
df = pd.DataFrame([base(co, e, k) for co in CO for e in ENDS for k in [1, 3]])
df["endpoint"] = [e for co in CO for e in ENDS for k in [1, 3]]
export(
    "models",
    df,
    "cohort endpoint model_spec n events py median_obs_fu P2_hr P2_lo P2_hi P3_hr P3_lo P3_hi P4_hr P4_lo P4_hi",
)
df = pd.concat(
    [
        multi(co, key).assign(pathway=key)
        for co in CO
        for key in ["1", "S", "3", "2", "4"]
    ]
)
export("progression", df, "cohort pathway profile hr_vs_P1 ci_low ci_high")
export(
    "no_condition",
    sub("d03a", endpoint="CMM", subgroup="Baseline_Start4", stratum="1_0CMD"),
    "cohort n_stratum events_stratum profile hr_vs_P1 ci_low ci_high",
)
sensrows = []
for co in CO:
    for spec, key in [
        ("Primary", "G02_"),
        ("Glycemic splines", "G05_"),
        ("No diabetes", "G06a"),
        ("Normal glycemia", "G07_"),
        ("Two-year landmark", "G09a"),
    ]:
        z = gs(co, "cmm", key).to_dict()
        sensrows.append({**z, "spec": spec})
    fixed = one(
        pd.read_csv(STATS / "same_sample_weights.csv"),
        cohort=co,
        method="eligible_unweighted",
    )
    sensrows.append(
        dict(
            cohort=co,
            spec="Unweighted subset",
            n=fixed.n,
            events=fixed.events,
            P4_hr=fixed.hr,
            P4_lo=fixed.lo,
            P4_hi=fixed.hi,
        )
    )
    for spec, key in [
        ("Original weights", "untrimmed"),
        ("Capped weights", "trim_1_99"),
    ]:
        z = one("cR11_02b", cohort=co, trimming=key).to_dict()
        sensrows.append({**z, "spec": spec})
export("sensitivity", pd.DataFrame(sensrows), "cohort spec n events P4_hr P4_lo P4_hi")
export("paired", tab("d01c"), "cohort prior_profile current_profile n_paired_all")
export(
    "transition",
    sub("d01d", spec="Primary_Locked", model_tier=["Model1", "Model3"]),
    "cohort endpoint model_tier transition_group n_group events_group hr ci_low ci_high q_bh_p3a",
)
export(
    "joint",
    sub("d01e2", spec="Primary_M3"),
    "cohort endpoint n_model events_model prior_added_wald_p q_bh_p3a",
)
export(
    "interactions",
    sub("d03b", endpoint="CMM"),
    "cohort subgroup wald_df p_int_raw q_bh_p3c_primary",
)
df = sub("d03a", cohort="CHARLS", endpoint="CMM")
df = df[~df.subgroup.str.contains("Nested")].copy()
df["label"] = df.stratum.map(sglab)
export(
    "subgroups",
    df,
    "subgroup stratum label n_stratum events_stratum profile hr_vs_P1 ci_low ci_high",
)
export(
    "curves", sub(addfile("spline_grid"), cohort="CHARLS"), "axis endpoint z hr lo hi"
)
export(
    "curve_tests",
    sub(addfile("spline_summary"), cohort="CHARLS", endpoint="CMM"),
    "axis overall_q_bh20 nonlin_q_bh20",
)
models = [
    "M3_Clinical_Base",
    "M3_plus_Profiles",
    "M3_plus_5Axes_Cont",
    "M3_plus_Conv_HbA1c_FPG_BMI",
]
export(
    "discrimination",
    pd.DataFrame([pm(co, e, m) for co in CO for e in ["CMM", "CVD"] for m in models]),
    "cohort endpoint model c_index c_ci_low c_ci_high delta_c_vs_M3 delta_c_vs_M3_ci_low delta_c_vs_M3_ci_high",
)
export(
    "calibration",
    pd.DataFrame([pred(co, "CMM", m) for co in CO for m in models]),
    "cohort t_eval_years model n events_by_t cal_slope oe_ratio ipcw_brier",
)
export(
    "bins",
    sub("d02c", endpoint="CMM"),
    "cohort model risk_bin n_bin events_by_t_raw mean_pred_cif obs_ipcw_cif",
)
q = pd.read_csv(
    ROOT / "phase2a/individual_records/charls_phase2a_clustered.csv",
    usecols=["profile_p4", "pc1", "pc2"] + ["z_" + k for k in AX],
)
assert len(q) == 9925
print(q[["pc1", "pc2"]].describe())
hist = []
for j, a in enumerate(AX):
    f, edges = np.histogram(q["z_" + a], bins=np.linspace(-4.25, 4.25, 35))
    hist.extend([(a, x, y, t) for x, y, t in zip(edges[:-1], edges[1:], f)])
export("hist", pd.DataFrame(hist, columns=["axis", "left", "right", "n"]))
ell = []
for pr, x in q.groupby("profile_p4"):
    xx = x[["pc1", "pc2"]].values.T
    m = xx.mean(axis=1)
    vs, U = np.linalg.eigh(np.cov(xx))
    rad = np.sqrt(-2 * np.log(0.32) * vs)
    th = np.linspace(0, 2 * np.pi, 161)
    xy = m[:, None] + U @ np.array([rad[0] * np.cos(th), rad[1] * np.sin(th)])
    ell.extend([("P" + str(pr), *m, a, b) for a, b in xy.T])
export("dispersion", pd.DataFrame(ell, columns=["profile", "mx", "my", "pc1", "pc2"]))
for f0, w, h, sz, op in [
    ("mini", 38.2, 27.5, 1.02, 0.16),
    ("full", 47, 44, 1.95, 0.35),
]:
    fig = plt.figure(figsize=(w / 25.4, h / 25.4), dpi=600)
    a = fig.add_axes([0, 0, 1, 1])
    a.axis("off")
    a.scatter(
        q.pc1,
        q.pc2,
        s=sz,
        c=np.array(C)[q.profile_p4.to_numpy() - 1],
        edgecolors="none",
        alpha=op,
    )
    a.set(xlim=(-5.2, 5.0), ylim=(-4.5, 4.3))
    assert (
        q.pc1.min() > -5.2
        and q.pc1.max() < 5
        and q.pc2.min() > -4.5
        and q.pc2.max() < 4.3
    )
    fig.savefig(V / ("cloud_" + f0 + ".png"), dpi=600, transparent=True)
    plt.close(fig)

V = PLOTS / "supplement" / "values"
V.mkdir(parents=True, exist_ok=True)
targs = {
    "cR11_01": "cohort variable stage_comparison smd_inc_vs_exc",
    "cR11_04a": "n events migration_pct_vs_prev ari_vs_prev_arm P4_hr P4_lo P4_hi",
    "a09": "crosstab col_1 col_2 col_3 col_4",
    "a08b": "profile elsa_denovo_boot_jacc_med",
    "a04b": "boot_jaccard_median",
    "a06b": "ari",
    "a08": "ari",
    "cR16_02": "cohort denominator profile n profile_n glycemic_tier",
    "cR16_03": "cohort sensitivity_id endpoint P4_hr P4_lo P4_hi",
    "cR13_02a": "ari_vs_5axis orig_P3_dest_pct_to_C1_C2_C3_C4",
    "cR16_04a": "ari_vs_5axis orig_P4_dest_pct_to_C1_C2_C3_C4",
    "cR13_02d": "cohort model_spec P3_hr P3_lo P3_hi",
    "b01": "cohort profile med_rule_family sample_scope model_spec hr ci_lo ci_hi",
    "b05a": "cohort profile med_rule_family model_spec shr ci_lo ci_hi events comp_deaths n",
    "b06": "cohort profile sensitivity_id hr ci_lo ci_hi n_total_model events_total_model",
    "r04": "cohort family remediation_model zph_profile_3df_p zph_global_p P4_hr P4_lo P4_hi",
    "d01a": "cohort n",
    "d01c": "cohort prior_profile current_profile n_paired_all",
    "d01e": "cohort endpoint spec term_block events_level n_level hr ci_low ci_high",
    "d01e2": "cohort endpoint spec prior_added_wald_p",
    "d03a": "cohort endpoint subgroup stratum n_stratum events_stratum profile hr_vs_P1 ci_low ci_high",
    "d03b": "cohort endpoint subgroup wald_df p_int_raw q_bh_p3c_primary q_bh_p3c_incl_nested",
}
for key, cols in targs.items():
    d = tab(key)
    if key in ["b05a", "b01"]:
        d = sub(d, med_rule_family="1*")
    if key == "a09":
        d = sub(d, crosstab="ELSA_M1_LocalProj_x_M3_DeNovo")
    if key == "b06":
        d = sub(d, profile="P4")
    if key == "d03a":
        d = sub(d, cohort="ELSA", endpoint="CMM")
    d[cols.split()].to_csv(V / (key + ".csv"), index=False)
for key, cols in [
    ("spline_summary", "cohort endpoint axis nonlin_q_bh20"),
    ("spline_grid", "cohort endpoint axis z hr lo hi"),
]:
    d = sub(addfile(key), cohort="ELSA")
    d[cols.split()].to_csv(V / (key + ".csv"), index=False)

for name, cols in [
    ("same_sample_weights", "cohort method n events ess hr lo hi"),
    (
        "state_standardization",
        "profile crude crude_lo crude_hi standardized standardized_lo standardized_hi standardized_difference standardized_difference_lo standardized_difference_hi",
    ),
    ("cumulative_profile_test", "cohort endpoint n events joint_p"),
]:
    export(name, pd.read_csv(STATS / (name + ".csv")), cols)

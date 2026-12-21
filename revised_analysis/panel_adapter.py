from pathlib import Path
import argparse
import numpy as np
import pandas as pd

FIELDS = [
    "ID",
    "wave",
    "age",
    "gender",
    "edu",
    "marry",
    "iadl",
    "total_cognition",
    "bloodweight",
    "bl_fasting",
    "bl_glu",
    "bl_hbalc",
    "bl_cho",
    "bl_hdl",
    "bl_ldl",
    "bl_tg",
    "bl_crp",
    "bl_crea",
]
COMMON = [
    "iwy",
    "iwm",
    "smoken",
    "drinkl",
    "diabe",
    "hearte",
    "stroke",
    "kidneye",
    "cancre",
    "memrye",
    "hibpe",
    "dyslipe",
    "systo",
    "diasto",
    "lgrip",
    "rgrip",
    "mheight",
    "mwaist",
    "adlab_c",
]
F32 = [
    "age",
    "edu",
    "iadl",
    "total_cognition",
    "bloodweight",
    "systo",
    "diasto",
    "lgrip",
    "rgrip",
    "mheight",
    "mwaist",
    "bmi",
    "bl_glu",
    "bl_cho",
    "bl_hdl",
    "bl_ldl",
    "bl_tg",
    "bl_crp",
    "bl_crea",
]
ALL = FIELDS + ["communityID", *COMMON, "rural", "bmi"]


def raw_panel(source):
    d = pd.read_stata(source, columns=ALL, convert_categoricals=False)
    return (
        d[d.wave.isin([1, 2, 3])]
        .copy()
        .sort_values(["ID", "wave"])
        .reset_index(drop=True)
    )


def expand(wide, fields):
    ext = pd.read_csv(
        fields, dtype={"ID": str}, usecols=FIELDS, float_precision="round_trip"
    )
    if (
        ext.duplicated(["ID", "wave"]).any()
        or not ext.ID.str.fullmatch(r"[0-9]{12}").all()
    ):
        raise ValueError(
            "Use the 12-digit harmonized ID with one record per interview wave."
        )
    if not ext.wave.isin([1, 2, 3]).all():
        raise ValueError("Use interview waves 1, 2 and 3 only.")
    mapping = {}
    for i in (1, 2, 3):
        mapping[i] = {
            **{f"r{i}{k}": k for k in COMMON},
            f"h{i}rural": "rural",
            f"r{i}mbmi": "bmi",
        }
    cols = [
        "ID",
        "communityID",
        "inw1",
        "inw2",
        "inw3",
        *[k for m in mapping.values() for k in m],
    ]
    h = pd.read_stata(wide, columns=cols, convert_categoricals=False)
    blocks = []
    for wave, m in mapping.items():
        z = (
            h.loc[h[f"inw{wave}"].eq(1), ["ID", "communityID", *m]]
            .rename(columns=m)
            .copy()
        )
        z["wave"] = wave
        blocks.append(z)
    d = pd.concat(blocks, ignore_index=True).merge(
        ext, on=["ID", "wave"], how="outer", validate="1:1", indicator=True
    )
    if not d._merge.eq("both").all():
        raise ValueError("Interview membership differs from Harmonized CHARLS D.")
    d = d[ALL].sort_values(["ID", "wave"]).reset_index(drop=True)
    types = {k: "float64" for k in ALL if k not in ["ID", "communityID"]}
    types.update({k: "float32" for k in F32})
    types.update(wave="int8", iwy="int16", iwm="int8", rural="int8")
    return d.astype(types)


def main():
    p = argparse.ArgumentParser(
        description="Optional CHARLS D long-file adapter. All outputs are restricted."
    )
    p.add_argument("--harmonized", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--source-panel", type=Path)
    g.add_argument("--fields", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Use a new or empty restricted directory.")
    a.out.mkdir(exist_ok=True, parents=True)
    fields = a.fields
    if a.source_panel:
        initial = raw_panel(a.source_panel)
        fields = a.out / "authorized_fields.csv"
        initial[FIELDS].to_csv(fields, index=False, float_format="%.17g")
    d = expand(a.harmonized, fields)
    target = a.out / "charls.dta"
    d.to_stata(
        target,
        write_index=False,
        version=118,
        data_label="CHARLS D analysis fields W1-W3",
    )
    out = raw_panel(target)
    pd.testing.assert_frame_equal(d[ALL], out[ALL], check_dtype=False, check_exact=True)
    if a.source_panel:
        pd.testing.assert_frame_equal(
            initial[ALL], out[ALL], check_dtype=False, check_exact=True
        )
    print(
        "Verified",
        len(out),
        "interviews and",
        len(ALL),
        "required fields. Do not redistribute these files.",
    )


if __name__ == "__main__":
    main()

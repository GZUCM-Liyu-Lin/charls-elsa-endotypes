import os
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import shutil

for key in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[key] = "1"
os.environ["PYTHONHASHSEED"] = "0"
REV = Path(os.environ["COHORT_WORK"]).resolve()
DATA = Path(os.environ["COHORT_RAW"]).resolve(strict=True)
RSCRIPT = Path(os.environ.get("COHORT_RSCRIPT") or shutil.which("Rscript") or "Rscript")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(None)
def raw(name):
    if Path(name).name != name:
        raise ValueError(name)
    files = sorted(f for f in DATA.rglob(name) if f.is_file())
    if not files:
        raise FileNotFoundError("Missing authorized source file " + name)
    if len(files) > 1 and len(set(map(digest, files))) != 1:
        raise ValueError(
            "Conflicting versions of "
            + name
            + " in source tree. Keep a single release in the selected input folder."
        )
    return files[0]


def folder(part):
    d = REV / part
    d.mkdir(parents=True, exist_ok=True)
    return d


P11_IND = folder("phase1_1/individual_records")
P2A_IND = folder("phase2a/individual_records")
P2A_JSON = REV / "phase2a/phase2a_locked_parameters.json"
PRE2B_IND = folder("pre2b/individual_records")
P2C_IND = folder("phase2c/individual_records")
INPUTS = [
    "charls.dta",
    "H_CHARLS_D_Data.dta",
    "CHARLS2013_Dataset.zip",
    "CHARLS2015r.zip",
    "CHARLS2018r.zip",
    "CHARLS2020r.zip",
    "CHARLS_W6.zip",
    "h_elsa_g3.dta",
    "wave_1_core_data_v3.dta",
    "wave_2_core_data_v4.dta",
    "wave_2_nurse_data_v2.dta",
    "wave_3_elsa_data_v4.dta",
    "wave_4_elsa_data_v3.dta",
    "wave_4_nurse_data.dta",
    "wave_5_elsa_data_v4.dta",
    "wave_6_elsa_data_v2.dta",
    "wave_7_elsa_data.dta",
    "wave_8_elsa_data_eul_v2.dta",
    "wave_9_elsa_data_eul_v2.dta",
    "wave_10_elsa_data_eul_v4.dta",
]


def inventory():
    return {
        n: {"bytes": raw(n).stat().st_size, "sha256": digest(raw(n))} for n in INPUTS
    }


def verify_schema():
    import pandas as pd
    from zipfile import ZipFile
    from panel_adapter import ALL

    health = "Health_Status_and_Functioning.dta"
    sample = "Sample_Infor.dta"
    archives = {
        "CHARLS2013_Dataset.zip": [health],
        "CHARLS2015r.zip": [health, sample],
        "CHARLS2018r.zip": [health, sample],
        "CHARLS2020r.zip": [health, sample, "Exit_Module.dta"],
        "CHARLS_W6.zip": [
            "CHARLS-W6-2023/" + sample,
            *[f"CHARLS-W6-{i}/" + health for i in (2021, 2022, 2023)],
        ],
    }
    for name in INPUTS:
        if name in archives:
            with ZipFile(raw(name)) as z:
                missing = set(archives[name]).difference(z.namelist())
        else:
            required = {
                "charls.dta": ALL,
                "H_CHARLS_D_Data.dta": [
                    "ID",
                    "raeducl",
                    "r3shlt",
                    "r3tr20",
                    "r3cancre",
                    "r3iwy",
                ],
                "h_elsa_g3.dta": [
                    "idauniq",
                    "r4agey",
                    "r4shlt",
                    "r4tr20",
                    "hh4hhid",
                    "r5iwstat",
                    "r6iwstat",
                ],
            }.get(name, ["idauniq"])
            with pd.io.stata.StataReader(raw(name)) as f:
                missing = set(required).difference(f.variable_labels())
        if missing:
            raise ValueError(
                name + " is missing required inputs: " + ", ".join(sorted(missing))
            )


if __name__ == "__main__":
    v = inventory()
    verify_schema()
    ref = Path(__file__).with_name("release_inputs.json")
    expected = json.loads(ref.read_text(encoding="utf8"))
    changed = [name for name in INPUTS if expected.get(name) != v[name]]
    (REV / "input_differences.json").write_text(
        json.dumps(changed, indent=2), encoding="utf8"
    )
    if changed:
        print(
            "Source checksums differ for",
            ", ".join(changed),
            ". Verify release and field equivalence before interpreting results.",
        )
    else:
        print("All source files match the reference version.")
    (REV / "input_manifest.json").write_text(json.dumps(v, indent=2), encoding="utf-8")
    print("Located", len(v), "authorized input files.")

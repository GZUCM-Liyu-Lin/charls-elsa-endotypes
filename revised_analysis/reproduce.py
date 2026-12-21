from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, hashlib, json, os, platform, shutil, subprocess, sys, time
import importlib


def actual_version(name):
    module = {"Pillow": "PIL", "scikit-learn": "sklearn", "PyMuPDF": "pymupdf"}.get(
        name, name
    )
    return importlib.import_module(module).__version__


HERE = Path(__file__).resolve().parent
VERSIONS = [
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "lifelines",
    "patsy",
    "statsmodels",
    "threadpoolctl",
    "matplotlib",
    "Pillow",
    "PyMuPDF",
]


def file_hash(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(
        description="Reconstruct the two baseline cohorts, endpoints, contrasts, tables and figures."
    )
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rscript", default=shutil.which("Rscript"))
    ap.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    if sys.flags.optimize:
        ap.error("Run without -O, because assertions are part of the checks.")
    if not args.rscript:
        ap.error("Rscript must be available on PATH or supplied via --rscript")
    raw = args.raw.resolve(strict=True)
    out = args.out.resolve()
    if (
        not raw.is_dir()
        or out.is_relative_to(raw)
        or out.is_relative_to(HERE)
        or HERE.is_relative_to(out)
    ):
        ap.error(
            "Use separate directories for licensed inputs, the code and the new results."
        )
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        ap.error(
            "Choose a new or empty output folder. Previously generated files will not be reused."
        )
    work = out / "private"
    stats = out / "results"
    plots = out / "publication"
    logs = work / "logs"
    for folder in (work, stats, plots, logs):
        folder.mkdir(parents=True, exist_ok=True)
    rscript = Path(shutil.which(args.rscript) or args.rscript).resolve(strict=True)
    env = os.environ.copy()
    env.update(
        COHORT_RAW=str(raw),
        COHORT_WORK=str(work),
        COHORT_RSCRIPT=str(rscript),
        COHORT_EXPORT=str(plots),
        COHORT_STATS=str(stats),
        PYTHONHASHSEED="0",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONIOENCODING="utf-8",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(work / "mpl"),
        SOURCE_DATE_EPOCH="1704067200",
    )
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = "1"
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONOPTIMIZE", None)
    ver = subprocess.run(
        [
            str(rscript),
            "--vanilla",
            "-e",
            "cat(as.character(getRversion()),as.character(packageVersion('survival')))",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    metadata = {
        "Python": platform.python_version(),
        "R and survival": ver,
        **{v: actual_version(v) for v in VERSIONS},
    }
    (out / "versions.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def invoke(task):
        label = task.split("/")[-1]
        program = HERE / (task + ".py")
        opts = []
        if task in (
            "prediction",
            "outcomes",
            "profiles",
            "paired",
            "continuous",
            "blood_weights",
            "short_window",
            "subgroups",
            "competing",
        ):
            opts = ["--data", str(work), "--out", str(stats)]
        if task == "validate":
            opts = ["--out", str(stats)]
        if task.startswith("Replot/"):
            program = plots / (task + ".py")
            if not args.preview:
                opts = ["--full"]
        start = time.monotonic()
        print("Starting", task, flush=True)
        path = logs / (label + ".log")
        with path.open("wb") as f:
            p = subprocess.run(
                [sys.executable, "-B", "-u", str(program), *opts],
                cwd=work,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if p.returncode:
            raise RuntimeError(
                f"{task} failed. Inspect {path}\n"
                + path.read_text(encoding="utf-8", errors="replace")[-1800:]
            )
        print(f"Finished {task} in {time.monotonic() - start:.1f} s", flush=True)

    def serial(lst):
        for task in lst:
            invoke(task)

    invoke("study")
    if args.check_only:
        print(
            "Input and software checks complete. Use a different empty output path for the full run."
        )
        return
    serial(["baseline", "eligibility", "derive_profiles", "baseline_states", "clocks"])
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        groups = [
            ["prediction"],
            ["cmm"],
            ["outcomes"],
            ["transitions", "paired"],
            ["multistate", "short_window"],
            ["age_pressure"],
            ["continuous"],
            ["subgroups"],
            ["checks_cox"],
            ["profiles"],
            ["selection"],
            ["competing"],
            ["blood_weights"],
            ["timing"],
        ]
        list(pool.map(serial, groups))
    serial(
        [
            "validate",
            "reconcile",
            "robustness",
            "paper_tables",
            "figure_data",
            "label_values",
            "companion_plots",
        ]
    )
    for f in (HERE / "Replot").rglob("*.py"):
        new = plots / f.relative_to(HERE)
        new.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(f, new)
    serial(
        [
            "Replot/draw",
            "Replot/supplement/suppfig",
            "Replot/journal_ga",
            "verify_exports",
        ]
    )
    sha = {
        p.relative_to(out).as_posix(): file_hash(p)
        for root in [plots, stats]
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    (out / "checksums.json").write_text(json.dumps(sha, indent=2), encoding="utf8")
    print(
        "Finished. Keep the private directory restricted. Review all aggregate outputs before disclosure.",
        flush=True,
    )


if __name__ == "__main__":
    main()

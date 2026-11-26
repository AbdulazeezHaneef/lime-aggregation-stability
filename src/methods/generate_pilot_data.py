"""
generate_pilot_data.py

Orchestrator for Work 4's pilot data generation. Per AGENT.md item 58,
this script, and only this script, owns:
  - the master-seed hierarchy (numpy.random.SeedSequence, .spawn() used
    recursively: rho -> draw(a) -> pool(b) -> selection(c) -> d-replicate(d))
  - the selection call for both arms (SP-LIME, random)
  - the d-replicate loop (source d: repeated LIME perturbation draws,
    fixed model, fixed instance)
  - the parquet write

Pure DGP functions are imported from generate_data.py, which owns none
of the above and is UNCHANGED by this rewrite.

Scope of this rewrite: resumability and crash safety for long, possibly
interrupted runs (the "power-outage" design). Nothing here touches
coefficient_stability_check.py, lime_repetition_check.py, or
hierarchy_convergence_check.py -- they import OUTPUT_ROOT, D_REPS etc.
from this module, so the path-anchoring fix below propagates to them
automatically with no edits of their own needed.
check_baseline_degenerate_at_reduced_d()'s NotImplementedError (in
hierarchy_convergence_check.py) is untouched -- still blocked on the
same missing allocation formula, not addressed here.

Scope note carried over: source (e) (GB-arm model-fitting stochasticity,
the "nonlinear robustness arm") is Phase 2 only per item 5.0/§7 and is
NOT part of this pilot script. This script fits a single logistic
regression per draw, matching the DGP's own functional form -- an
ASSUMPTION (AGENT.md never states the pilot's fitted-model family
explicitly).

====================== UNRESOLVED / PLACEHOLDER VALUES ======================
Not stated anywhere in AGENT.md (draft 25). Replace before running a real
pilot:

  RHO_GRID        -- not in AGENT.md itself, but now backed outside it:
                     0.0 is the mandatory baseline (item 48/52); 0.6 is
                     AGENT.md's own real-world anchor (item 2, eGFR-ACR);
                     0.3 is Cohen's (1988, "Statistical Power Analysis
                     for the Behavioral Sciences," p.185) conventional
                     "medium" correlation benchmark (r~.10/.30/.50 =
                     small/medium/large); 0.9 brackets a near-collinear
                     stress case above the real anchor.
  D_REPS          -- set to 150 as throwaway scaffolding, not a final
                     value. lime_repetition_check.py derives the real
                     number via Casella & Berger (2002)'s relative-SE
                     formula, sqrt(2/(n-1)), reapplied from source (a)
                     to source (d).
  MODEL FAMILY    -- logistic regression assumed (see scope note above).
  LimeTabularExplainer / SubmodularPick exact constructor signature and
  attribute names below (random_state handling, sp_obj.V / .sp_explanations)
  were checked against the installed lime==0.2.0.1 source earlier in this
  project; re-verify against whatever lime version is actually installed
  wherever this runs.
===============================================================================

====================== CRASH SAFETY / RESUMABILITY ==========================
Every output file (draw parquet, model_coefficients.parquet, the
manifest) is written via atomic_write(): write to a temp file in the
same directory, fsync the temp file, os.replace() it over the target
(POSIX-atomic for the rename itself), then fsync the containing
directory. Confirmed independently (not taken on faith): POSIX rename()
guarantees namespace atomicity only, not data durability across a power
loss -- the classic ext4 "data loss" discussion, a PostgreSQL mailing-
list thread, and a systems-engineering Q&A thread all converge on
exactly this write-fsync-rename-fsync-dir sequence as the fix.
Directory fsync is wrapped in try/except: os.open() on a directory
raises on Windows (no directory file descriptors there), so it degrades
gracefully there -- still atomic, just not proven power-loss-durable
for that one narrow directory-entry case on that platform.

Resume logic: on startup, if run_manifest.json already exists, its
recorded config is compared EXACTLY against the current module
constants. Match -> the recorded root_seed_entropy is reused (confirmed
empirically: SeedSequence.spawn(n)'s first k children are identical to
a fresh SeedSequence.spawn(k) call from the same entropy, so appending
to RHO_GRID or raising N_DRAWS_PER_RHO between runs is safe and
reproduces every already-written draw's seed exactly). Mismatch ->
RuntimeError, not a silent new run: AGENT.md item 58 fixes this
script's output path literally (no hash-namespacing), so a config
change landing in the same directory would otherwise silently splice
two configs' draws together with no record of it having happened.

A draw counts as done only if BOTH its parquet file and a matching row
in model_coefficients.parquet exist (checked against the final,
atomically-written names only -- a half-written file can never appear
at those names in the first place). Parquet missing -> full recompute
(expensive: the LIME calls, confirmed ~52-56s/draw during testing).
Parquet present but coefficient row missing -> cheap recompute only:
replay the same seed up to the model fit (confirmed ~0.06s, roughly
1000x cheaper) and append the coefficient row, skipping the LIME work
entirely. This split is why the coefficient write happens AFTER the
parquet write within a draw, not before -- the reverse order would mean
a crash between the two leaves a coefficient row with no parquet behind
it, which the completeness check can't safely interpret as "redo the
cheap part only."

A failed draw (exception during the LIME work) is logged to
failure_log.jsonl ({rho, rho_index, draw_idx, error, traceback,
timestamp}) and left with no output files, so it's retried automatically
on the next invocation via the same completeness check -- no separate
blacklist or retry bookkeeping needed. The log itself is a plain
append, not run through atomic_write(): it's diagnostic, not load-
bearing, and draw completion is always decided by the real output
files, never by this log.
===============================================================================
"""
import datetime
import json
import os
import pathlib
import traceback

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from lime.lime_tabular import LimeTabularExplainer
from lime.submodular_pick import SubmodularPick

from generate_data import generate_dataset, FEATURE_COLUMNS, TRUE_FEATURE
from package_version_check import check_versions

# ----------------------------- CONFIG ---------------------------------
RHO_GRID = [0.0, 0.3, 0.6, 0.9]
N_DRAWS_PER_RHO = 30
N_TRAIN = 2000
N_POOL = 1000
B = 20
NUM_FEATURES = 10
NUM_SAMPLES = 5000
D_REPS = 150

# Anchored to the script's own location, not the current working
# directory: Path(__file__).resolve() -> .../src/methods/generate_pilot_data.py;
# two .parent steps up -> .../src; three -> repo root. Correct as long as
# this file stays at src/methods/generate_pilot_data.py (two levels below
# repo root) -- move the file and this silently resolves to a different,
# still-valid-looking path, so update this if the file moves.
# Confirmed by testing from two different cwds that the old cwd-relative
# version gave two different output locations; this does not.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
OUTPUT_ROOT = _REPO_ROOT / "data" / "raw" / "pilot"  # item 58: literal path, do not change


# --------------------------- ATOMIC WRITES -----------------------------
def _fsync_dir(dir_path: pathlib.Path):
    """fsync a directory so a completed rename is durable past a power
    loss, not just visible to other processes in memory. Wrapped in
    try/except: raises on Windows (no directory file descriptors
    there) -- degrades to "still atomic, not proven power-loss-durable
    for this one case on that platform" rather than crashing the run."""
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except (OSError, NotImplementedError):
        pass


def atomic_write(path: pathlib.Path, write_fn):
    """Durable write: write_fn(tmp_path) populates a temp file in the
    same directory as `path` (so os.replace stays on one filesystem),
    which is then fsynced, atomically renamed over `path`, and the
    containing directory fsynced. write_fn takes the temp path and
    writes to it with whatever library owns the format (pandas,
    json.dump, ...) -- confirmed fsync on a freshly reopened read-only
    handle still flushes data written by a different, already-closed
    handle (fsync operates per-inode, not per-fd). Temp filename is
    suffixed with the PID: doesn't fix concurrent-run safety (out of
    scope -- single machine, intermittent power is the stated scenario)
    but removes the one case where it would matter, for free."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    write_fn(tmp_path)
    # O_RDWR, not O_RDONLY: Windows' fsync (_commit/FlushFileBuffers) needs
    # a write-capable handle even though we're not writing through it here;
    # POSIX doesn't care either way. O_RDONLY worked in testing because
    # testing only ran on Linux -- confirmed broken on Windows by an actual
    # run, not caught beforehand.
    fd = os.open(str(tmp_path), os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp_path), str(path))
    _fsync_dir(path.parent)


def atomic_write_parquet(path: pathlib.Path, df: pd.DataFrame):
    atomic_write(path, lambda tmp: df.to_parquet(tmp, index=False))


def atomic_write_json(path: pathlib.Path, obj):
    def _write(tmp):
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2)
    atomic_write(path, _write)


# ----------------------------- LIME PLUMBING ---------------------------
# Unchanged from the previous version -- these three functions were
# already verified against the installed lime source and were not part
# of this round's fixes.

def make_explainer(training_data: np.ndarray, seed: np.random.SeedSequence) -> LimeTabularExplainer:
    rs = int(seed.generate_state(1, dtype=np.uint32)[0])
    return LimeTabularExplainer(
        training_data=training_data,
        feature_names=FEATURE_COLUMNS,
        class_names=["0", "1"],
        discretize_continuous=False,
        random_state=rs,
    )


def select_sp_lime(pool_df: pd.DataFrame, predict_fn, seed: np.random.SeedSequence):
    explainer = make_explainer(pool_df[FEATURE_COLUMNS].values, seed)
    sp_obj = SubmodularPick(
        explainer,
        pool_df[FEATURE_COLUMNS].values,
        predict_fn,
        method="full",
        num_features=NUM_FEATURES,
        num_exps_desired=B,
        num_samples=NUM_SAMPLES,
        top_labels=None,  # see item 59 history: prevents candidate generation
                           # from mixing label-0/label-1 explanations across
                           # the pool (confirmed empirically: 173/300 missing
                           # label-1 without this, 0/300 with it)
    )
    selected_idx = list(sp_obj.V)
    explanations = list(sp_obj.sp_explanations)
    return selected_idx, explanations, explainer


def select_random(pool_df: pd.DataFrame, rng: np.random.Generator):
    idx = rng.choice(len(pool_df), size=B, replace=False)
    return list(idx)


def x1_weight_from_explanation(explanation) -> float:
    as_map = dict(explanation.as_list())
    for key, weight in as_map.items():
        if key.startswith(TRUE_FEATURE):
            return weight
    raise KeyError(f"{TRUE_FEATURE} not found in explanation: {as_map}")


def run_d_replicates(instance_row: np.ndarray, training_data: np.ndarray,
                      predict_fn, seed: np.random.SeedSequence, d_reps: int = None):
    """d_reps resolved from the module-level D_REPS constant INSIDE the
    function body (not bound at def-time) so a later reassignment of
    generate_pilot_data.D_REPS is honored rather than silently ignored."""
    if d_reps is None:
        d_reps = D_REPS
    child_seeds = seed.spawn(d_reps)
    weights = np.empty(d_reps)
    r2s = np.empty(d_reps)
    for r, child in enumerate(child_seeds):
        explainer = make_explainer(training_data, child)
        exp = explainer.explain_instance(
            instance_row, predict_fn,
            num_features=NUM_FEATURES, num_samples=NUM_SAMPLES,
        )
        weights[r] = x1_weight_from_explanation(exp)
        r2s[r] = exp.score
    return weights, r2s


# ------------------------- PER-DRAW WORK, SPLIT -------------------------
# Split into a cheap part (source a: training draw + model fit) and an
# expensive part (sources b/c/d: pool, selection, LIME replicates) so a
# resume can redo only whichever part is actually missing. Both the full
# path and the coefficient-only resume path call draw_seed.spawn(3)
# themselves, exactly once per draw_seed object -- confirmed empirically
# that calling .spawn() a second time on the SAME already-spawned object
# advances its internal counter and gives DIFFERENT children than a
# fresh call would, so this split only stays reproducible because each
# draw_seed is used in exactly one spawn(3) call per process invocation.

def fit_model_and_coef(train_seed: np.random.SeedSequence, rho: float, draw_idx: int):
    train_rng = np.random.default_rng(train_seed)
    train_df = generate_dataset(train_rng, N_TRAIN, rho)

    # Unregularized MLE, matching the EPV/MLE theory (Peduzzi, van Smeden,
    # Morris/White/Crowther) that item 55 uses to justify n=2000. sklearn
    # 1.9.1 deprecates penalty=None in favor of C=np.inf (confirmed
    # identical coefficients, no deprecation warning). Default
    # LogisticRegression() is L2-penalized, C=1.0 -- a different,
    # unstated assumption the EPV citations don't justify.
    model = LogisticRegression(C=np.inf)
    model.fit(train_df[FEATURE_COLUMNS].values, train_df["Y"].values)

    coef_row = {
        "rho": rho, "draw": draw_idx,
        "intercept": float(model.intercept_[0]),
        "realized_corr_x1_x2": float(np.corrcoef(train_df["X1"], train_df["X2"])[0, 1]),
    }
    for feat, coef in zip(FEATURE_COLUMNS, model.coef_[0]):
        coef_row[f"coef_{feat}"] = float(coef)

    return model, train_df, coef_row


def run_lime_work(model, train_df: pd.DataFrame, pool_seed, c_seed, rho: float) -> pd.DataFrame:
    predict_fn = model.predict_proba

    pool_rng = np.random.default_rng(pool_seed)
    pool_df = generate_dataset(pool_rng, N_POOL, rho)

    sp_c_seed, rand_c_seed = c_seed.spawn(2)
    rows = []

    sp_idx, sp_explanations, _ = select_sp_lime(pool_df, predict_fn, sp_c_seed)
    d_seeds_sp = sp_c_seed.spawn(len(sp_idx))
    for instance_pos, (pool_i, d_seed) in enumerate(zip(sp_idx, d_seeds_sp)):
        instance_row = pool_df.iloc[pool_i][FEATURE_COLUMNS].values
        weights, r2s = run_d_replicates(instance_row, train_df[FEATURE_COLUMNS].values,
                                         predict_fn, d_seed)
        for r in range(len(weights)):
            rows.append({
                "method": "sp_lime", "instance_pos": instance_pos,
                "pool_index": pool_i, "replicate": r,
                "x1_weight": weights[r], "r2": r2s[r],
            })

    rand_c_rng = np.random.default_rng(rand_c_seed)
    rand_idx = select_random(pool_df, rand_c_rng)
    d_seeds_rand = rand_c_seed.spawn(len(rand_idx))
    for instance_pos, (pool_i, d_seed) in enumerate(zip(rand_idx, d_seeds_rand)):
        instance_row = pool_df.iloc[pool_i][FEATURE_COLUMNS].values
        weights, r2s = run_d_replicates(instance_row, train_df[FEATURE_COLUMNS].values,
                                         predict_fn, d_seed)
        for r in range(len(weights)):
            rows.append({
                "method": "random", "instance_pos": instance_pos,
                "pool_index": pool_i, "replicate": r,
                "x1_weight": weights[r], "r2": r2s[r],
            })

    return pd.DataFrame(rows)


# ------------------------------ RESUME STATE ----------------------------
def current_config() -> dict:
    return {
        "RHO_GRID": RHO_GRID,
        "N_DRAWS_PER_RHO": N_DRAWS_PER_RHO,
        "N_TRAIN": N_TRAIN,
        "N_POOL": N_POOL,
        "B": B,
        "NUM_FEATURES": NUM_FEATURES,
        "NUM_SAMPLES": NUM_SAMPLES,
        "D_REPS": D_REPS,
        "model": "LogisticRegression(C=np.inf)",
    }


def load_or_init_manifest(version_report: dict):
    """Returns (root_seed, manifest_dict, is_resume). On a config match
    against an existing manifest, reuses its root_seed_entropy and
    appends a resume timestamp (cheap -- confirmed ~8ms/draw-equivalent
    for writes this size, negligible). On mismatch, raises rather than
    silently starting a new run in the same, AGENT.md-item-58-fixed
    directory -- that would splice two configs' draws together with the
    manifest only ever recording the latest one."""
    manifest_path = OUTPUT_ROOT / "run_manifest.json"
    cfg = current_config()

    if manifest_path.exists():
        with open(manifest_path) as f:
            existing = json.load(f)
        if existing.get("config") == cfg:
            root_seed = np.random.SeedSequence(existing["root_seed_entropy"])
            existing.setdefault("resumed_at", []).append(
                datetime.datetime.utcnow().isoformat() + "Z"
            )
            atomic_write_json(manifest_path, existing)
            print(f"[generate_pilot_data] RESUMING existing run "
                  f"(entropy={existing['root_seed_entropy']}, "
                  f"{len(existing['resumed_at'])} resume(s) so far)")
            return root_seed, existing, True
        else:
            raise RuntimeError(
                f"Config mismatch against existing manifest at {manifest_path}.\n"
                f"  Existing config: {existing.get('config')}\n"
                f"  Current config:  {cfg}\n"
                f"Refusing to proceed: reusing the existing root entropy against a "
                f"different config would silently splice two configs' draws together "
                f"in the same output directory, with no record of it happening. "
                f"Either revert the config change, or move/clear {OUTPUT_ROOT} first "
                f"if you intend this to be a genuinely new run."
            )

    try:
        import subprocess
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        git_commit = None

    root_seed = np.random.SeedSequence()
    manifest = {
        "root_seed_entropy": root_seed.entropy,
        "git_commit": git_commit,
        "config": cfg,
        "package_versions": version_report["installed"],
        "package_version_mismatches": version_report["mismatches"],
        "resumed_at": [],
    }
    atomic_write_json(manifest_path, manifest)
    print(f"[generate_pilot_data] NEW RUN, wrote {manifest_path}")
    print(f"[generate_pilot_data] root SeedSequence.entropy = {root_seed.entropy}")
    if git_commit is None:
        print("[generate_pilot_data] WARNING -- no git commit recorded (not a repo, "
              "git unavailable, or run from an uncommitted tree). Reproducing this "
              "run later needs BOTH the entropy above AND the exact code that "
              "produced it; without a commit hash that second half isn't pinned.")
    return root_seed, manifest, False


def load_existing_coefficients():
    """Returns (rows_list, keys_set). Starts empty on a true first run;
    on resume, loads whatever coefficient rows already exist so the
    completeness check and the incremental append both have the right
    starting point."""
    coef_path = OUTPUT_ROOT / "model_coefficients.parquet"
    if coef_path.exists():
        df = pd.read_parquet(coef_path)
        rows = df.to_dict("records")
        keys = {(r["rho"], r["draw"]) for r in rows}
        return rows, keys
    return [], set()


def append_coefficient_row(coef_rows: list, coef_row: dict):
    """Read-modify-write the WHOLE coefficient file through atomic_write
    on every draw, not an in-memory list flushed once at the end --
    confirmed negligible cost (~8ms/draw averaged over 120 rows) against
    the ~52-56s/draw LIME cost it's protecting."""
    coef_rows.append(coef_row)
    coef_path = OUTPUT_ROOT / "model_coefficients.parquet"
    atomic_write_parquet(coef_path, pd.DataFrame(coef_rows))


def log_failure(rho: float, rho_index: int, draw_idx: int, exc: Exception):
    """Plain append, not atomic_write: diagnostic only, never consulted
    to decide whether a draw is complete (the real output files decide
    that), so partial-write safety here isn't load-bearing."""
    entry = {
        "rho": rho, "rho_index": rho_index, "draw_idx": draw_idx,
        "error": repr(exc),
        "traceback": traceback.format_exc(),
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
    }
    log_path = OUTPUT_ROOT / "failure_log.jsonl"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"[generate_pilot_data] FAILED rho={rho} draw={draw_idx}: {exc!r} "
          f"(logged to {log_path}; no output files written, will retry next run)")


# ---------------------------------- MAIN ---------------------------------
def main():
    version_report = check_versions(strict=True)
    root_seed, manifest, is_resuming = load_or_init_manifest(version_report)
    coef_rows, coef_keys = load_existing_coefficients()

    rho_seeds = root_seed.spawn(len(RHO_GRID))

    n_skipped = n_full = n_coef_only = n_failed = 0

    for rho_index, (rho, rho_seed) in enumerate(zip(RHO_GRID, rho_seeds)):
        draw_seeds = rho_seed.spawn(N_DRAWS_PER_RHO)
        out_dir = OUTPUT_ROOT / f"rho={rho}"

        for draw_idx, draw_seed in enumerate(draw_seeds):
            parquet_path = out_dir / f"draw={draw_idx}.parquet"
            has_parquet = parquet_path.exists()
            has_coef = (rho, draw_idx) in coef_keys

            if has_parquet and has_coef:
                n_skipped += 1
                continue

            # Exactly one spawn(3) call on this draw_seed object, whichever
            # branch below runs -- see module docstring on why that matters.
            train_seed, pool_seed, c_seed = draw_seed.spawn(3)

            try:
                model, train_df, coef_row = fit_model_and_coef(train_seed, rho, draw_idx)

                if not has_parquet:
                    replicate_df = run_lime_work(model, train_df, pool_seed, c_seed, rho)
                    atomic_write_parquet(parquet_path, replicate_df)
                    print(f"[generate_pilot_data] wrote {parquet_path} ({len(replicate_df)} rows)")
                    n_full += 1
                else:
                    n_coef_only += 1

                if not has_coef:
                    append_coefficient_row(coef_rows, coef_row)
                    coef_keys.add((rho, draw_idx))

            except Exception as exc:
                log_failure(rho, rho_index, draw_idx, exc)
                n_failed += 1
                continue

    print(f"[generate_pilot_data] done. skipped={n_skipped} full_recompute={n_full} "
          f"coef_only_recompute={n_coef_only} failed={n_failed}")
    if n_failed:
        print(f"[generate_pilot_data] {n_failed} draw(s) failed and were logged to "
              f"{OUTPUT_ROOT / 'failure_log.jsonl'} -- rerun this script to retry them "
              f"(no separate retry step needed; they have no output files, so the "
              f"completeness check picks them up automatically).")


if __name__ == "__main__":
    main()

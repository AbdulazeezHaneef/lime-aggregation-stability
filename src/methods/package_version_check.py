"""
package_version_check.py

Standalone environment check -- confirms installed package versions match
AGENT.md §4's pinned environment before any pilot compute is spent. Per
§8 this is the "always ready" script: no data dependency, nothing to
calibrate, just a fail-fast gate.

Exposes check_versions() so generate_pilot_data.py imports and calls it
first thing in main(), rather than duplicating version-detection logic,
and so the same installed-versions dict gets written into the
reproducibility manifest (run_manifest.json) alongside the seed entropy.
"""
import importlib.metadata
import sys

# AGENT.md §4's pinned environment.
PINNED_VERSIONS = {
    "numpy": "2.5.4",
    "pandas": "3.1.0",
    "scikit-learn": "1.9.1",
    "shap": "0.54.1",
    "lime": "0.2.0.1",
    "matplotlib": "3.11.2",
}


def get_installed_versions() -> dict:
    """Distribution names (importlib.metadata), not import names --
    e.g. 'scikit-learn', not 'sklearn'. Verified against this sandbox's
    installed packages before relying on it."""
    versions = {}
    for pkg in PINNED_VERSIONS:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    versions["python"] = sys.version.split()[0]
    return versions


def check_versions(strict: bool = False) -> dict:
    """
    Compares installed versions against AGENT.md §4's pins.
    Returns {"installed": {...}, "pinned": {...}, "mismatches": [...]}.
    strict=True raises on any mismatch or missing package -- use this
    from generate_pilot_data.py so a drifted environment stops the run
    before compute is spent, not after. strict=False just warns and
    returns the report (used for a manual/CI check).
    """
    installed = get_installed_versions()
    mismatches = []
    for pkg, pinned in PINNED_VERSIONS.items():
        actual = installed.get(pkg)
        if actual != pinned:
            mismatches.append({"package": pkg, "pinned": pinned, "installed": actual})

    report = {"installed": installed, "pinned": dict(PINNED_VERSIONS), "mismatches": mismatches}

    if mismatches:
        msg = "Package version mismatch vs AGENT.md §4:\n" + "\n".join(
            f"  {m['package']}: pinned={m['pinned']} installed={m['installed']}"
            for m in mismatches
        )
        if strict:
            raise RuntimeError(msg)
        print(f"[package_version_check] WARNING -- {msg}")
    else:
        print("[package_version_check] all pinned versions match.")

    return report


if __name__ == "__main__":
    check_versions(strict=False)

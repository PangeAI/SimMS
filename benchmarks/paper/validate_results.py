"""Verify checksum integrity and zero-mismatch parity across shipped paper manifests."""
import gzip
import hashlib
import json
from pathlib import Path

MANIFESTS = Path(__file__).resolve().parent / "manifests"


def read(name: str):
    return json.loads((MANIFESTS / name).read_text())


def main() -> None:
    errors = []
    panels = read("panels.json")
    axes_bytes = gzip.decompress((MANIFESTS / "axes.json.gz").read_bytes())
    axes_sha = hashlib.sha256(axes_bytes).hexdigest()
    if axes_sha != panels["axes_sha256"]:
        errors.append(["axes.json.gz", f"sha256 mismatch: {axes_sha} != {panels['axes_sha256']}"])

    stats = {"axes_sha256_verified": axes_sha == panels["axes_sha256"]}
    for key, field in [
        ("backend_parity", "bitwise_match"),
        ("cross_host_parity", "bitwise_match"),
        ("sparse_dense_parity", "exact_subset_bitwise_match"),
    ]:
        rows = read(f"{key}.json")
        mismatches = sum(not r[field] for r in rows)
        stats[key] = {"comparisons": len(rows), "mismatches": mismatches}
        if mismatches:
            errors.append([key, f"{mismatches} mismatches"])

    oracle = read("oracle_parity.json")
    stats["direct_oracle"] = {
        "comparisons": len(oracle),
        "score_mismatches": sum(r["score_mismatches"] for r in oracle),
        "flag_mismatches": sum(r["flag_mismatches"] for r in oracle),
        "max_abs_diff": max(r["max_abs_diff"] for r in oracle if r["max_abs_diff"] is not None),
    }
    if any(r["score_mismatches"] or r["flag_mismatches"] or not r["complete"] for r in oracle):
        errors.append(["oracle_parity", "failed or incomplete oracle record"])

    print(json.dumps({"verified_manifests": stats, "errors": errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

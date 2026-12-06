#!/usr/bin/env python3
"""Recompute low_temp_approx, asymptotic_approx and high_temp_approx in a results
CSV using the rebuilt rust_ising binary. Other columns are passed through untouched."""
import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

NAN = float("nan")


def last_line(stdout):
  return [l for l in stdout.splitlines() if l.strip()][-1]


def make_parsers(n_points):
  """column -> (rust subcommand, parser for the binary's last output line).
  Edit these if the new binary's output format changes."""
  def high_log(line):
    log2_pert, sign = [s.strip() for s in line.split(",")[:2]]
    pert = 2.0 ** float(log2_pert)
    base = 2.0 ** -n_points
    p = base + pert if sign == "-" else base - pert
    return p if p > 0 else NAN
  
  def high(line):
    return 1.0-float(line.split(",")[0])

  def low(line):
    return float(line.split(",")[0])

  def asym(line):
    return float(line.split(",")[0])

  return {
    "low_temp_approx": ("low-conv", low),
    "asymptotic_approx": ("asymptotic-match", asym),
    "high_temp_approx": ("high-conv", high),
  }


def compute(binary, ising_file, mode, parser, T):
  try:
    result = subprocess.run(
      [binary, ising_file, mode, "-T", repr(T)],
      capture_output=True, text=True, check=True,
    )
    return parser(last_line(result.stdout))
  except (subprocess.CalledProcessError, ValueError, IndexError) as e:
    print(f"FAILED {mode} T={T!r}: {e}", file=sys.stderr)
    return NAN


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("csv_in")
  ap.add_argument("ising_file")
  ap.add_argument("--rust-binary",
    default="~/rust_ising_and_python_tools/rust_ising/target/release/rust_ising")
  ap.add_argument("--n-points", type=int, default=36,
    help="number of spins N (36 for 6x6, 216 for 6x6x6)")
  ap.add_argument("-o", "--output", help="default: <input>.updated.csv")
  ap.add_argument("--inplace", action="store_true")
  ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
  args = ap.parse_args()

  binary = os.path.expanduser(args.rust_binary)
  if not os.access(binary, os.X_OK):
    sys.exit(f"rust binary not found or not executable: {binary}")

  with open(args.csv_in, newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

  cols = make_parsers(args.n_points)
  missing = [c for c in cols if c not in fieldnames]
  if missing:
    sys.exit(f"CSV is missing columns: {missing}")

  # one run per (column, temperature); duplicate T rows share a result
  temps = sorted({float(r["T"]) for r in rows})
  with ThreadPoolExecutor(args.jobs) as ex:
    futures = {
      (col, T): ex.submit(compute, binary, args.ising_file, cols[col][0],
                          cols[col][1], T)
      for col in cols for T in temps
    }
    results = {k: f.result() for k, f in futures.items()}

  for r in rows:
    T = float(r["T"])
    for col in cols:
      r[col] = repr(results[(col, T)])

  out = args.csv_in if args.inplace else (
    args.output or os.path.splitext(args.csv_in)[0] + ".updated.csv")
  tmp = out + ".tmp"
  with open(tmp, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)
  os.replace(tmp, out)

  n_bad = sum(1 for v in results.values() if v != v)   # NaN check
  print(f"wrote {out}: {len(rows)} rows, {len(results)} values, {n_bad} failed")


if __name__ == "__main__":
  main()

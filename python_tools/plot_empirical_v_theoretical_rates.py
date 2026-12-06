import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter



parser = argparse.ArgumentParser(
    description = "Reads processed csv and outputs a nice graph")
parser.add_argument("input_csv", help="input csv", metavar="input-csv")
parser.add_argument("--output-file", default="emp_v_rate.pdf", 
                    help="output file name")
parser.add_argument("--x-min", type=float, default=1e-2)
parser.add_argument("--y-min", type=float, default=None)
parser.add_argument("--x-max", type=float, default=None)
parser.add_argument("--y-max", type=float, default=1.0)
parser.add_argument("--annotate", action="store_true",
                    help="label every visible point with its T and rate")
parser.add_argument("--error-output-file", default="error_v_T.pdf",
                    help="output file for the theory-vs-empirical error plot")
parser.add_argument("--error-clip-pct", type=float, default=100,
                    help="ignore the most extreme points when setting the y limits "
                         "of the error plot (e.g. 95 keeps the central 95%%)")
args=parser.parse_args();

REQUIRED_COLS=["T","n_runs","n_hits","n_plateaus","n_exponentials",
               "empirical_dominant_rate","dominant_weight","low_temp_approx",
               "asymptotic_approx","high_temp_approx","mode_complete",
               "tail_fraction","tail_efolds","theory_testable","hit_frac",
               "error_bar_lo", "error_bar_hi", "high_zero_weight"]

data=pd.read_csv(args.input_csv)

missing = [c for c in REQUIRED_COLS if c not in data.columns]
if missing:
  raise SystemExit(f"CSV is missing columns {missing}; regenerate it.")

HIT_THRESH = 0.75

rate=data["empirical_dominant_rate"]
lo_err = np.maximum(rate-data["error_bar_lo"], 0)
hi_err = np.maximum(data["error_bar_hi"]-rate, 0)
final_peak_not_reached = data["high_zero_weight"].astype(bool)
reached = data["hit_frac"] >= HIT_THRESH

fig, ax = plt.subplots(figsize=(12, 8))
for peak_reached in (True, False):
  for is_reached, color in ((True, "k"), (False, "C1")):
    m = (peak_reached != final_peak_not_reached) & (reached == is_reached)
    ax.errorbar(data.loc[m, "T"], rate[m],
                 yerr=[lo_err[m], hi_err[m]],
                 fmt="o", ms=6, color=color, capsize=2,
                 mfc=color if peak_reached else "none")

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_ylabel("rate")

mask_high = data["T"] >= 5e1
mask_low = data["T"] <= 2e0


l1, = ax.plot(data["T"], data["asymptotic_approx"], "--", color="C2")


l2, = ax.plot(
    data.loc[mask_high, "T"],
    data.loc[mask_high, "high_temp_approx"],
    "--", color="C3"
)

l3, = ax.plot(
    data.loc[mask_low, "T"],
    data.loc[mask_low, "low_temp_approx"],
    "--", color="C4"
)

pct = HIT_THRESH *100
handles = [
    Line2D([], [], marker="o", ls="", color="k", label=rf"$\geq${pct:g}% runs hit"),
    Line2D([], [], marker="o", ls="", color="C1", label=rf"<{pct:g}% runs hit"),
    Line2D([], [], marker="o", ls="", color="gray", label="slow peak hit"),
    Line2D([], [], marker="o", ls="", color="gray", mfc="none",
           label="slow peak not hit"),
    l1, 
    l2, l3,
    ]
labels = [h.get_label() for h in handles]
labels[4:] = [
    "asymptotic series",
    "high temperature perturbation series",
              "low temperature perturbation series"]
ax.legend(handles, labels)
if args.y_min is None:
  y_bot = min(rate)
else:
  y_bot = args.y_min
ax.set_ylim(top=1, bottom=y_bot)
ax.set_xlim(left=args.x_min, right=args.x_max)
ax.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2,10), numticks=200))
ax.xaxis.set_minor_formatter(NullFormatter())   # ticks but no labels
ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=20))
if args.annotate:
  x0, x1 = ax.get_xlim()
  y0, y1 = ax.get_ylim()
  inview = (np.isfinite(rate) & (rate > 0)
            & data["T"].between(x0, x1) & rate.between(y0, y1))
  for T, r in zip(data.loc[inview, "T"], rate[inview]):
    ax.annotate(f"{T:.3g}", (T, r),
                textcoords="offset points", xytext=(0, 8),
                ha="center")

    # ---- empirical vs theoretical rate errors, as a graph ----
theory = pd.Series(np.nan, index=data.index)
source = pd.Series("", index=data.index)
theory[mask_low] = data.loc[mask_low, "low_temp_approx"]
source[mask_low] = "low"
theory[mask_high] = data.loc[mask_high, "high_temp_approx"]
source[mask_high] = "high"
theory = theory.where(theory > 0)            # zero/negative theory -> no comparison

fig.tight_layout()
fig.savefig(args.output_file, dpi=200)

slow_peak_hit = ~final_peak_not_reached

ok = theory.notna() & rate.notna()
ok &= slow_peak_hit
abs_err = (rate - theory)[ok]
rel_err = abs_err / theory[ok]
# empirical error bars, expressed relative to the theory value
abs_yerr = [lo_err[ok], hi_err[ok]]
rel_yerr = [lo_err[ok] / theory[ok], hi_err[ok] / theory[ok]]

fig2, (ax_rel, ax_abs) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
def symlog_limits(vals, linthresh, pct, pad=0.06):
  """y-limits covering the plotted values only, padded in symlog space."""
  vals = np.asarray(vals, dtype=float)
  vals = vals[np.isfinite(vals)]
  if vals.size == 0:
    return None
  if pct < 100:
    tail = (100 - pct) / 2
    lo, hi = np.percentile(vals, [tail, 100 - tail])
  else:
    lo, hi = vals.min(), vals.max()
  lo, hi = min(lo, 0.0), max(hi, 0.0)            # always keep the zero line in view
  f = lambda x: np.sign(x) * np.log10(1 + np.abs(x) / linthresh)
  finv = lambda y: np.sign(y) * linthresh * (10 ** np.abs(y) - 1)
  flo, fhi = f(lo), f(hi)
  span = max(fhi - flo, 1e-9)
  return finv(flo - pad * span), finv(fhi + pad * span)

x_lo = args.x_min
x_hi = args.x_max if args.x_max is not None else np.inf
vis = (data["T"] >= x_lo) & (data["T"] <= x_hi)

fig2, (ax_rel, ax_abs) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
for ax_e, err, yerr, label in (
    (ax_rel, rel_err, rel_yerr, "relative error  (rate − theory) / theory"),
    (ax_abs, abs_err, abs_yerr, "absolute error  rate − theory")):
  for src, color in (("low", "C4"), ("high", "C3")):
    s = (source[ok] == src).to_numpy()
    ax_e.errorbar(data.loc[ok, "T"][s], err[s],
                  yerr=[yerr[0][s], yerr[1][s]],
                  fmt="o", ms=6, color=color, capsize=2,
                  label=f"{src} temperature series")
  ax_e.axhline(0, color="gray", lw=1)
  ax_e.set_xscale("log")

  shown = err[vis[ok]]                      # only points inside the x window
  shown = shown[np.isfinite(shown)]
  nz = np.abs(shown[shown != 0])
  linthresh = 0.1 * np.median(nz) if nz.size else 1e-3
  ax_e.set_yscale("symlog", linthresh=linthresh)
  lims = symlog_limits(shown, linthresh, args.error_clip_pct)
  if lims is not None:
    ax_e.set_ylim(*lims)                    # error bars beyond this are clipped
  ax_e.set_ylabel(label)
  ax_e.legend()
ax_abs.set_xlabel("T")
ax_abs.set_xlim(left=args.x_min, right=args.x_max)
ax_abs.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2,10), numticks=200))
ax_abs.xaxis.set_minor_formatter(NullFormatter())
ax_abs.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=20))
fig2.tight_layout()
fig2.savefig(args.error_output_file, dpi=200)




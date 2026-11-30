"""Replot BER/BLER from exact counts; zero-error points use triangles only."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root, rows, metric, error_key, total_key):
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for i, seed in enumerate((42, 43)):
        for j, channel in enumerate(("awgn", "tdl-a")):
            axis = axes[i, j]
            for k, name in enumerate(("b0", "b1", "b2", "nrx")):
                selected = sorted([r for r in rows if int(r["training_seed"]) == seed
                                   and r["channel"] == channel and r["receiver"] == name],
                                  key=lambda r: float(r["snr_db"]))
                assert len(selected) == 9
                snr = [float(r["snr_db"]) for r in selected]
                errors = [int(r[error_key]) for r in selected]
                totals = [int(r[total_key]) for r in selected]
                values = [e/n if e else 1/n for e, n in zip(errors, totals)]
                positive = [n for n, e in enumerate(errors) if e]
                axis.semilogy(snr, values, "o-", markevery=positive, color=f"C{k}", label=name.upper())
                zero = [n for n, e in enumerate(errors) if not e]
                axis.scatter([snr[n] for n in zero], [values[n] for n in zero],
                             color=f"C{k}", marker="v", zorder=3)
            axis.set(title=f"{channel.upper()}, seed {seed}", xlabel="Data-symbol Es/N0 (dB)",
                         ylabel=f"TB {metric.upper()}")
            axis.set_xticks(snr)
            axis.grid(True, which="both", alpha=.3)
            axis.legend()
    unit = "bits" if metric == "ber" else "TBs"
    figure.suptitle(f"Paired observations; triangles = zero observed errors at 1/N{unit}")
    figure.tight_layout()
    figure.savefig(root / f"{metric}_all.png", dpi=180)
    figure.savefig(root / f"{metric}_all.pdf")
    plt.close(figure)


def main():
    root = Path(__file__).resolve().parent
    with (root / "metrics_all.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 144 and all(int(r["total_blocks"]) == 4096 for r in rows)
    for args in (("ber", "bit_errors", "total_bits"), ("bler", "block_errors", "total_blocks")):
        plot(root, rows, *args)


if __name__ == "__main__":
    main()

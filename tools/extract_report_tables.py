"""Extract the historical report's printed tables without re-estimating metrics."""

import csv
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/alpha158-alpha360-factor-research-2026-10-29.pdf"
OUTPUT = ROOT / "results"
MODELS = {"lightgbm", "xgboost", "mlp", "resmlp", "gru", "tcn", "transformer", "lstm"}
FEATURES = {"alpha158", "alpha360"}
POOLS = {"沪深全 A": "all_a", "最小市值 10%": "small_tenth"}
WINDOWS = {"1d", "2_5", "2_10", "2_20"}
METRIC_PATTERN = (
    r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(\d+\.\d+)%\s+"
    r"(-?\d+\.\d+)\s+(\d+\.\d+)%"
)
SUMMARY_ROW = re.compile(rf"^\s*(alpha158|alpha360)\s+(\w+)\s+{METRIC_PATTERN}\s*$")
DETAIL_ROW = re.compile(rf"^\s*(1d|2_5|2_10|2_20)\s+{METRIC_PATTERN}\s*$", re.M)
DETAIL_HEADING = re.compile(r"^\s*3\.\d+\s+(沪深全 A|最小市值 10%)：(\w+)/(\w+)\s*$", re.M)
METRICS = ["rank_ic", "icir_reported", "positive_ic_pct", "g10_minus_g1_bp_per_day", "coverage_pct"]


def extract(pages):
    summary = {}
    pool = None
    for page_number, page in enumerate(pages[1:3], start=2):
        for line in page.splitlines():
            if re.fullmatch(r"\s*2\.1\s+沪深全 A\s*", line):
                pool = "all_a"
            elif re.fullmatch(r"\s*2\.2\s+最小市值 10%\s*", line):
                pool = "small_tenth"
            elif re.match(r"\s*2\.3\s+", line):
                break
            row = SUMMARY_ROW.match(line)
            if row and pool:
                feature, model, *metrics = row.groups()
                key = (pool, feature, model)
                if key in summary:
                    raise ValueError(f"Repeated summary row: {key}")
                summary[key] = (*metrics, page_number)

    details = {}
    for page_number, page in enumerate(pages, start=1):
        heading = DETAIL_HEADING.search(page)
        if not heading:
            continue
        label, feature, model = heading.groups()
        for window, *metrics in DETAIL_ROW.findall(page):
            key = (POOLS[label], feature, model, window)
            if key in details:
                raise ValueError(f"Repeated detail row: {key}")
            details[key] = (*metrics, page_number)

    expected = {(pool, feature, model) for pool in POOLS.values()
                for feature in FEATURES for model in MODELS}
    if set(summary) != expected or set(details) != {(*key, w) for key in expected for w in WINDOWS}:
        raise ValueError("The report did not yield both complete tables.")
    for key, values in summary.items():
        if details[(*key, "2_10")][:-1] != values[:-1]:
            raise ValueError(f"Summary and detail metrics disagree: {key}")
    return summary, details


def write_table(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow([*columns, *METRICS, "pdf_page"])
        writer.writerows([*key, *values] for key, values in rows.items())


def main():
    text = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(REPORT), "-"],
        capture_output=True, check=True, encoding="utf-8",
    ).stdout
    summary, details = extract(text.split("\f"))
    OUTPUT.mkdir(exist_ok=True)
    columns = ["pool", "feature", "model"]
    write_table(OUTPUT / "published_summary_2_10d.csv", columns, summary)
    write_table(OUTPUT / "published_metrics_by_window.csv", [*columns, "label_window"], details)
    print(f"Verified {len(summary)} summary rows and {len(details)} rows by label window.")


if __name__ == "__main__":
    main()

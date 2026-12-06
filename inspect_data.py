"""
Inspect a Special Eurobarometer 554 file (.sav) before modelling.

Usage:
    python inspect_data.py data/ZA8844.sav                 # list all variables
    python inspect_data.py data/ZA8844.sav --search AI     # search names and labels
    python inspect_data.py data/ZA8844.sav --var qb1_1     # show answer categories
"""

import argparse
import pyreadstat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--search", help="keyword to look for in variable names and labels")
    parser.add_argument("--var", help="show value labels and counts for one variable")
    args = parser.parse_args()

    df, meta = pyreadstat.read_sav(args.path, apply_value_formats=False)
    labels = meta.column_names_to_labels

    if args.var:
        name = args.var
        print(f"{name}: {labels.get(name)}")
        value_labels = meta.variable_value_labels.get(name, {})
        counts = df[name].value_counts(dropna=False).sort_index()
        for value, count in counts.items():
            print(f"  {value!s:>8}  {value_labels.get(value, ''):<45} n={count}")
        return

    print(f"Rows: {len(df)}  Columns: {df.shape[1]}\n")
    keyword = args.search.lower() if args.search else None
    for name in df.columns:
        label = labels.get(name) or ""
        if keyword and keyword not in name.lower() and keyword not in label.lower():
            continue
        print(f"{name:<15} {label}")


if __name__ == "__main__":
    main()

"""Standardize and deduplicate one or more downstream source tables."""
import argparse
from pathlib import Path

import pandas as pd
from rdkit import rdBase

from cgim.data.curation import curate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--smiles-column", action="append", required=True)
    parser.add_argument("--label-column", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len({len(args.input), len(args.source), len(args.smiles_column), len(args.label_column)}) != 1:
        parser.error("Provide one source name, SMILES column, and label column per input")
    args.output.mkdir(parents=True, exist_ok=True)
    retained = []
    for path, source, smiles, label in zip(args.input, args.source, args.smiles_column, args.label_column):
        frame, audit = curate(pd.read_csv(path, keep_default_na=False), smiles, label, source)
        audit.to_csv(args.output / f"{source}_audit.csv", index=False)
        retained.append(frame)
    frame = pd.concat(retained, ignore_index=True)
    disagreements = frame.groupby("InChIKey").label.nunique()
    conflict = frame.InChIKey.isin(disagreements[disagreements > 1].index)
    frame.loc[conflict].to_csv(args.output / "cross_source_conflicts.csv", index=False)
    frame = frame.loc[~conflict].copy()
    provenance = frame.groupby("InChIKey").apply(
        lambda rows: ";".join(f"{r.source}:{r.raw_row_id}" for r in rows.itertuples()))
    sources = frame.groupby("InChIKey").source.agg(lambda names: ";".join(sorted(set(names))))
    frame = frame.drop_duplicates("InChIKey")
    frame["source_rows"] = frame.InChIKey.map(provenance)
    frame["source"] = frame.InChIKey.map(sources)
    frame.to_csv(args.output / "curated.csv", index=False)
    print(f"RDKit {rdBase.rdkitVersion}: retained {len(frame)} unique labeled molecules")


if __name__ == "__main__":
    main()

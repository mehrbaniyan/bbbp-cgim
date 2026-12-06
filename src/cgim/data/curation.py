"""Chemical identity curation and validation of released downstream splits."""
from pathlib import Path

import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from rdkit.Chem.Scaffolds import MurckoScaffold


def scaffold(smiles):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)
    except (ValueError, RuntimeError):
        return None


def standardize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Invalid or empty SMILES")
    mol = std.LargestFragmentChooser().choose(mol)
    mol = std.Normalizer().normalize(mol)
    mol = std.Uncharger().uncharge(mol)
    Chem.SanitizeMol(mol)
    tautomer = std.TautomerEnumerator()
    tautomer.SetRemoveSp3Stereo(False)
    tautomer.SetRemoveBondStereo(False)
    tautomer.SetReassignStereo(True)
    mol = tautomer.Canonicalize(mol)
    Chem.SanitizeMol(mol)
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    key = inchi.MolToInchiKey(mol)
    if not key:
        raise ValueError("Missing InChIKey")
    return canonical, key


def curate(frame, smiles_column, label_column, source):
    records = []
    for position, row in enumerate(frame.to_dict("records")):
        item = dict(row, raw_row_id=position, source=source, status="retained")
        try:
            label = float(row[label_column])
            if label not in (0, 1):
                raise ValueError("Expected binary label 0 or 1")
            smiles, key = standardize(str(row[smiles_column]))
            item.update(SMILES_raw=str(row[smiles_column]), SMILES_standardized=smiles,
                        InChIKey=key, label=int(label))
        except (ValueError, RuntimeError, TypeError) as error:
            item.update(status="standardization_failed", reason=str(error))
        records.append(item)
    audit = pd.DataFrame(records)
    if "InChIKey" not in audit:
        raise ValueError("No structures passed standardization")
    valid = audit.status.eq("retained")
    conflicts = audit.loc[valid].groupby("InChIKey").label.nunique()
    audit.loc[valid & audit.InChIKey.isin(conflicts[conflicts > 1].index), "status"] = "label_conflict"
    keep = audit.loc[audit.status.eq("retained")]
    audit.loc[keep.index[keep.InChIKey.duplicated()], "status"] = "same_label_duplicate"
    return audit.loc[audit.status.eq("retained")].copy(), audit


def image_ready(row):
    """Reuse only images whose declared structure equals the standardized molecule."""
    declared = row.get("image_smiles", row.get("SMILES_raw", ""))
    mol = Chem.MolFromSmiles(str(declared))
    if mol is None or Chem.MolToSmiles(mol, isomericSmiles=True) != row["SMILES_standardized"]:
        return False
    try:
        folder = Path(row["image_path"])
        views = sorted(p for p in folder.glob("*.png") if p.name != "scaffold.png")
        if not views:
            return False
        for path in views[:2]:
            with Image.open(path) as image:
                if image.convert("RGB").getbbox() is None:
                    return False
        return True
    except (OSError, ValueError, TypeError):
        return False


def verify_splits(frame):
    if not frame["split"].isin(("train", "val", "test")).all():
        raise ValueError("Split must be train, val/validation, or test")
    if frame.InChIKey.duplicated().any():
        raise ValueError("Duplicate full InChIKeys in supplied splits")
    for column in ("SMILES_standardized", "scaffold"):
        if frame[column].isna().any():
            raise ValueError(f"Missing {column}")
        if frame.groupby(column, dropna=False).split.nunique().gt(1).any():
            raise ValueError(f"Cross-split {column} overlap")
    if set(frame["label"]) - {0, 1}:
        raise ValueError("Labels must be binary 0 or 1")
    if set(frame.split) != {"train", "val", "test"}:
        raise ValueError("All three partitions must contain compounds")


def load_exact_splits(directory, image_manifest):
    """Attach image paths by full identity while preserving every supplied row."""
    parts = []
    for split, filename in (("train", "train.csv"), ("val", "validation.csv"), ("test", "test.csv")):
        path = Path(directory) / filename
        if split == "val" and not path.exists():
            path = Path(directory) / "val.csv"
        part = pd.read_csv(path, keep_default_na=False)
        if "split" in part and not part.split.replace({"validation": "val", "valid": "val"}).eq(split).all():
            raise ValueError(f"Wrong partition labels in {path}")
        part["split"] = split
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    for row in frame.itertuples():
        canonical, key = standardize(row.SMILES_standardized)
        if key != row.InChIKey or canonical != row.SMILES_standardized:
            raise ValueError(f"Nonstandard identity in exact splits: {row.InChIKey}")
    frame["scaffold"] = frame.SMILES_standardized.map(scaffold)
    verify_splits(frame)
    if image_manifest.InChIKey.duplicated().any():
        raise ValueError("Image manifest must contain unique InChIKeys")
    assets = image_manifest.set_index("InChIKey")
    for row in frame.itertuples():
        if row.InChIKey not in assets.index:
            raise ValueError(f"Missing image metadata for {row.InChIKey}")
        asset = assets.loc[row.InChIKey].to_dict()
        if not image_ready(dict(asset, SMILES_standardized=row.SMILES_standardized)):
            raise ValueError(f"Unverified or missing images for {row.InChIKey}")
    frame["image_path"] = [assets.loc[key, "image_path"] for key in frame.InChIKey]
    return frame

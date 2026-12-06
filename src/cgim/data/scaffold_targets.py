"""Distinguish empty scaffold targets from unavailable nonempty targets."""
from pathlib import Path

from PIL import Image
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles


def scaffold_core(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Invalid or empty molecule")
    return MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def scaffold_target_status(smiles, folder):
    """A missing PNG alone cannot establish that embedding failed."""
    try:
        core = scaffold_core(smiles)
    except (ValueError, RuntimeError, TypeError) as error:
        return "invalid_scaffold", str(error)
    if not isinstance(folder, str) or not Path(folder).is_dir():
        return "missing_image_directory", "Molecular image directory is unavailable"
    if not core:
        return "empty_scaffold", "Use an explicit black reconstruction target"
    path = Path(folder) / "scaffold.png"
    if not path.is_file():
        return "missing_nonempty_target", "Nonempty core has no scaffold PNG"
    try:
        with Image.open(path) as image:
            if image.convert("RGB").getbbox() is None:
                return "black_nonempty_target", "Nonempty core has an all-black scaffold PNG"
    except (OSError, ValueError) as error:
        return "unreadable_nonempty_target", str(error)
    return "rendered_scaffold", "Readable nonblack scaffold PNG"


def load_scaffold_target(smiles, folder, image_size):
    status, reason = scaffold_target_status(smiles, folder)
    if status == "empty_scaffold":
        return Image.new("RGB", image_size, (0, 0, 0))
    if status != "rendered_scaffold":
        raise ValueError(f"{status}: {reason} ({folder})")
    with Image.open(Path(folder) / "scaffold.png") as image:
        return image.convert("RGB")

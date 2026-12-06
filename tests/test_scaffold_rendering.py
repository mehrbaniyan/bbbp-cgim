"""Small regression checks; no PyMOL installation or training required."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cgim.data.generator import DatasetGenerator
from cgim.data.preparation import prepare_pretrain_frame
from cgim.data.scaffold_targets import load_scaffold_target, scaffold_target_status


class ScaffoldRenderingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_only_empty_cores_can_use_missing_or_black_targets(self):
        folder = self.root / "images"
        folder.mkdir()
        self.assertEqual(scaffold_target_status("CCC", str(folder))[0], "empty_scaffold")
        self.assertIsNone(load_scaffold_target("CCC", str(folder), (8, 8)).getbbox())
        self.assertEqual(scaffold_target_status("c1ccccc1", str(folder))[0], "missing_nonempty_target")
        with self.assertRaisesRegex(ValueError, "missing_nonempty_target"):
            load_scaffold_target("c1ccccc1", str(folder), (8, 8))
        Image.new("RGB", (8, 8)).save(folder / "scaffold.png")
        self.assertEqual(scaffold_target_status("c1ccccc1", str(folder))[0], "black_nonempty_target")
        (folder / "scaffold.png").write_bytes(b"not a PNG")
        self.assertEqual(scaffold_target_status("c1ccccc1", str(folder))[0], "unreadable_nonempty_target")
        Image.new("RGB", (8, 8), "white").save(folder / "scaffold.png")
        self.assertEqual(scaffold_target_status("c1ccccc1", str(folder))[0], "rendered_scaffold")
        # Empty cores remain black even if a stale nonblack PNG exists.
        self.assertIsNone(load_scaffold_target("CCC", str(folder), (8, 8)).getbbox())

    def test_nonempty_embedding_failure_stops_molecule_processing(self):
        renderer = DatasetGenerator.__new__(DatasetGenerator)
        renderer.image_size = (8, 8)
        with patch("cgim.data.generator.AllChem.EmbedMolecule", return_value=-1), \
             patch.object(renderer, "_render_single_view") as render:
            with self.assertRaisesRegex(ValueError, "Nonempty scaffold embedding failed"):
                renderer._process_molecule("c1ccccc1", str(self.root), 0)
            render.assert_not_called()

    def test_export_uses_selected_conformer_coordinates(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
        ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=2, randomSeed=42))
        expected = mol.GetConformer(ids[1]).GetPositions()

        class FakePyMol:
            def load(self, path, name):
                self.exported = Chem.MolFromMolFile(path, removeHs=False).GetConformer().GetPositions()

            def png(self, path, **kwargs):
                Image.new("RGB", (8, 8), "white").save(path)

            def __getattr__(self, name):
                return lambda *args, **kwargs: None

        renderer = DatasetGenerator.__new__(DatasetGenerator)
        renderer._cmd = FakePyMol()
        renderer.image_size = (8, 8)
        with patch("cgim.data.generator.Path", side_effect=lambda name: self.root / name):
            renderer._render_single_view(mol, (0, 0, 0), self.root / "view.png", conf_id=ids[1])
        np.testing.assert_allclose(renderer._cmd.exported, expected, atol=0.00006)
        self.assertFalse(np.allclose(renderer._cmd.exported, mol.GetConformer(ids[0]).GetPositions()))

    def test_failed_embedding_is_logged_without_an_eligible_image_path(self):
        source = self.root / "input.csv"
        pd.DataFrame([{"smiles": "c1ccccc1"}]).to_csv(source, index=False)
        renderer = DatasetGenerator(str(source), str(self.root / "output.csv"),
                                    str(self.root), "render", num_views=1)
        with patch("cgim.data.generator.AllChem.EmbedMolecule", return_value=-1):
            frame = renderer.generate_dataset()
        self.assertTrue(pd.isna(frame.loc[0, "image_path"]))
        self.assertEqual(frame.loc[0, "render_status"], "failed")
        self.assertIn("Nonempty scaffold embedding failed", frame.loc[0, "render_error"])

    def test_black_nonempty_cached_target_is_not_treated_as_complete(self):
        renderer = DatasetGenerator.__new__(DatasetGenerator)
        renderer.num_views = 1
        Image.new("RGB", (8, 8)).save(self.root / "scaffold.png")
        Image.new("RGB", (8, 8), "white").save(self.root / "img_0.png")
        self.assertFalse(renderer._is_molecule_processed(str(self.root), "c1ccccc1"))
        self.assertTrue(renderer._is_molecule_processed(str(self.root), "CCC"))

    def test_view_sampling_passes_conformer_id_to_renderer(self):
        renderer = DatasetGenerator.__new__(DatasetGenerator)
        renderer.image_size, renderer.num_views, renderer.n_conformers = (8, 8), 2, 2
        with patch.object(renderer, "_render_single_view") as render, \
             patch("cgim.data.generator.random.random", return_value=0), \
             patch("cgim.data.generator.random.choice", return_value=1):
            renderer._process_molecule("CCCC", str(self.root), 0)
        self.assertEqual(render.call_args_list[0].kwargs["conf_id"], 0)
        self.assertEqual(render.call_args_list[1].kwargs["conf_id"], 1)

    def test_preparation_excludes_failed_targets_before_fitting_and_records_rows(self):
        rows = []
        for i, smiles in enumerate(("CCC", "CCCC", "c1ccccc1", "Cc1ccccc1", "Oc1ccccc1")):
            folder = self.root / str(i)
            folder.mkdir()
            if i == 2:
                Image.new("RGB", (8, 8), "white").save(folder / "scaffold.png")
            if i == 4:
                Image.new("RGB", (8, 8)).save(folder / "scaffold.png")
            rows.append(dict(smiles=smiles, image_path=str(folder)))
        source = self.root / "input.csv"
        pd.DataFrame(rows).to_csv(source, index=False)
        frame, _, _ = prepare_pretrain_frame(source, sample_size=None, clusters=(2, 2),
            components=1, audit_dir=self.root / "audit")
        self.assertEqual(set(frame.smiles), {"CCC", "CCCC", "c1ccccc1"})
        audit = pd.read_csv(self.root / "audit" / "scaffold_target_audit.csv")
        self.assertEqual(len(audit), 5)
        self.assertEqual(int(audit.retained.sum()), 3)
        self.assertEqual(set(audit.loc[~audit.retained, "scaffold_target_status"]),
                         {"missing_nonempty_target", "black_nonempty_target"})

    def test_dataset_rejects_missing_nonempty_target(self):
        from cgim.data.datasets import Molecule3DDatasetUSPre
        frame = pd.DataFrame([dict(smiles="c1ccccc1", image_path=str(self.root),
            cluster_2=0, scaffold_svd=np.zeros(1, dtype=np.float32))])
        data = Molecule3DDatasetUSPre(frame, smiles_column="smiles", label_column1="cluster_2",
            label_column2="cluster_2", svd_components=object(), scaffold_svd_dim=1)
        with self.assertRaisesRegex(ValueError, "missing_nonempty_target"):
            data[0]


if __name__ == "__main__":
    unittest.main()

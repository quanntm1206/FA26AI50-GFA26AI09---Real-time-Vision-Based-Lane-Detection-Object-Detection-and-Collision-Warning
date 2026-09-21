import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class NotebookAndEnvironmentTests(unittest.TestCase):
    def test_smoke_notebook_code_runs_when_started_from_notebooks_directory(self):
        notebook = json.loads((ROOT / "notebooks" / "01_lane_baselines.ipynb").read_text(encoding="utf-8"))
        namespace = {"__name__": "__notebook_smoke__"}
        previous = Path.cwd()
        try:
            os.chdir(ROOT / "notebooks")
            with redirect_stdout(StringIO()):
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        exec(compile("".join(cell["source"]), "01_lane_baselines.ipynb", "exec"), namespace)
        finally:
            os.chdir(previous)
        self.assertTrue(namespace["SMOKE_MODE"])
        self.assertEqual(namespace["PROJECT_ROOT"], ROOT)

    def test_lane_environment_contains_test_and_notebook_runtime(self):
        environment = (ROOT / "envs" / "lane.yml").read_text(encoding="utf-8")
        for dependency in ("pytest", "jupyterlab", "ipykernel"):
            self.assertIn(dependency, environment)


if __name__ == "__main__":
    unittest.main()

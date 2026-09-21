from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class DepthEnvironmentDocumentationTests(unittest.TestCase):
    def test_setup_guide_covers_gpu_data_jupyter_and_failure_gates(self) -> None:
        guide = (ROOT / "SETUP_ENVIRONMENT.md").read_text(encoding="utf-8")

        for required in (
            "RTX 5060 Ti",
            "nvidia-smi",
            "torch.cuda.is_available()",
            "03_KHANG_DEPTH_TTC",
            "00_SHARED_INTEGRATION",
            "prepare_member_view.py",
            "ADAS_DATA_ROOT",
            "adas-depth",
            "adas-metric3d",
            "adas-unidepth",
            "COMPATIBILITY PENDING",
            "03_depth_ttc_baselines.ipynb",
        ):
            self.assertIn(required, guide)
        self.assertNotIn("C:\\Users\\", guide)

    def test_depth_environment_uses_blackwell_compatible_pytorch_base(self) -> None:
        environment = (ROOT / "envs" / "depth.yml").read_text(encoding="utf-8")

        self.assertIn("name: adas-depth", environment)
        self.assertIn("python=3.11", environment)
        self.assertIn("torch==2.11.0+cu128", environment)
        self.assertIn("torchvision==0.26.0+cu128", environment)
        self.assertNotIn("pytorch-cuda=12.1", environment)

    def test_metric3d_and_unidepth_have_isolated_environment_templates(self) -> None:
        metric3d = (ROOT / "envs" / "metric3d.yml").read_text(encoding="utf-8")
        unidepth = (ROOT / "envs" / "unidepth.yml").read_text(encoding="utf-8")

        self.assertIn("name: adas-metric3d", metric3d)
        self.assertIn("python=3.10", metric3d)
        self.assertIn("torch==2.11.0+cu128", metric3d)
        self.assertNotIn("torch==2.0.1", metric3d)
        self.assertIn("name: adas-unidepth", unidepth)
        self.assertIn("python=3.11", unidepth)
        self.assertIn("torch==2.11.0+cu128", unidepth)


if __name__ == "__main__":
    unittest.main()

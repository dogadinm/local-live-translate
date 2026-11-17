import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from compare_metrics import compare
from gpu_metrics import NvidiaMemorySampler, parse_gpu_memory
from main import parse_args
from metrics import Metrics
from transcriber import Transcriber


class ComputeTests(unittest.TestCase):
    def construct(self, device, default, requested, supported):
        model = Mock()
        with patch("transcriber.best_device", return_value=(device, default)), \
             patch("ctranslate2.get_supported_compute_types", return_value=set(supported)), \
             patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=model)}):
            Transcriber(compute_type=requested)
        return model.call_args.kwargs

    def test_auto_preserves_defaults(self):
        self.assertEqual(self.construct("cuda", "float16", "auto", [])['compute_type'], "float16")
        self.assertEqual(self.construct("cpu", "int8", "auto", [])['compute_type'], "int8")

    def test_explicit_supported_precision_is_forwarded(self):
        self.assertEqual(self.construct("cuda", "float16", "int8_float16", ["int8_float16"])
                         ['compute_type'], "int8_float16")

    def test_unsupported_precision_fails(self):
        with self.assertRaisesRegex(ValueError, "not supported on cpu"):
            self.construct("cpu", "int8", "int8_float16", ["int8", "float32"])

    def test_cli(self):
        self.assertEqual(parse_args([]).whisper_compute_type, "auto")
        self.assertEqual(parse_args(["--whisper-compute-type", "int8_float16"])
                         .whisper_compute_type, "int8_float16")


class GpuTests(unittest.TestCase):
    def test_parse_multiple_devices_and_missing_memory(self):
        samples = parse_gpu_memory('GPU-a, "GPU, A", 123\nGPU-b, B, [N/A]\nGPU-c, C, nan\nbad\n')
        self.assertEqual(len(samples), 3)
        self.assertEqual(samples[0]["name"], "GPU, A")
        self.assertEqual(samples[0]["memory_used_mib"], 123)
        self.assertIsNone(samples[1]["memory_used_mib"])
        self.assertIsNone(samples[2]["memory_used_mib"])

    def test_command_is_bounded_and_without_shell(self):
        with patch("gpu_metrics.shutil.which", return_value="nvidia-smi"), \
             patch("gpu_metrics.subprocess.run", return_value=SimpleNamespace(stdout="GPU-a, A, 42")) as run:
            self.assertEqual(NvidiaMemorySampler().sample()[0]["memory_used_mib"], 42)
            self.assertEqual(run.call_args.kwargs["timeout"], 2)
            self.assertNotIn("shell", run.call_args.kwargs)

    def test_unavailable_and_timeout_are_reported_without_failing_run(self):
        for error in (RuntimeError("missing"), subprocess.TimeoutExpired("nvidia-smi", 2)):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as temp:
                metrics = Metrics(temp, gpu=True)
                with patch("gpu_metrics.NvidiaMemorySampler.sample", side_effect=error):
                    metrics._sample_gpu()
                metrics.finish()
                metrics.close()
                report = json.loads((Path(temp) / "summary.json").read_text())
                self.assertEqual(report["outcome"], "completed")
                self.assertIn("gpu_sampling_error", report["metadata"])

    def test_gpu_report_compares_by_uuid_and_old_report_is_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            before = Metrics(Path(temp) / "before")
            after = Metrics(Path(temp) / "after", gpu=True)
            def sample():
                after._sampler_stop.set()
                return [{"uuid": "GPU-a", "name": "A", "memory_used_mib": 123}]
            with patch("gpu_metrics.NvidiaMemorySampler.sample", side_effect=sample):
                after._sample_gpu()
            before.close()
            after.close()
            result = compare(before.directory, after.directory)
            self.assertIn("different gpu_sampling", result)
            line = next(line for line in result.splitlines() if "VRAM sampled max" in line)
            self.assertIn("n/a", line)
            self.assertIn("123.000", line)

    def test_finished_run_ignores_inflight_gpu_result(self):
        with tempfile.TemporaryDirectory() as temp:
            metrics = Metrics(temp, gpu=True)
            def sample():
                metrics.finish()
                return [{"uuid": "GPU-a", "name": "A", "memory_used_mib": 123}]
            with patch("gpu_metrics.NvidiaMemorySampler.sample", side_effect=sample):
                metrics._sample_gpu()
            metrics.close()
            report = json.loads((Path(temp) / "summary.json").read_text())
            self.assertNotIn("gpu_GPU-a_memory_mib", report["stats"])


if __name__ == "__main__":
    unittest.main()

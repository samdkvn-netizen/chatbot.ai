"""Kiểm thử đơn vị cho công cụ chẩn đoán & soak monitor ``tools/berry_diagnostics.py``."""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import memory  # noqa: E402
from tools import berry_diagnostics as diag  # noqa: E402


class DiagnosticsToolTests(unittest.TestCase):
    def test_check_sqlite_read_only_and_log_tail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "diag.db"
            logp = Path(td) / "diag.log"
            memory.remember("Mình thích Python", kind="preference", db_path=dbp)
            logp.write_text(
                "2026-12-10 INFO ok\n2026-12-10 ERROR sample error\n",
                encoding="utf-8",
            )

            sq = diag.check_sqlite(dbp)
            self.assertTrue(sq["exists"])
            self.assertEqual(sq["quick_check"], "ok")
            self.assertEqual(sq["memories_active"], 1)

            lg = diag.check_log_errors(logp)
            self.assertTrue(lg["exists"])
            self.assertEqual(lg["error_lines_in_tail"], 1)

    def test_soak_monitor_single_sample_csv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "soak.db"
            logp = Path(td) / "soak.log"
            out_csv = Path(td) / "soak.csv"
            memory.remember("Test soak", kind="project", db_path=dbp)
            logp.write_text("2026-12-10 INFO started\n", encoding="utf-8")

            with mock.patch.object(diag, "get_berry_processes", return_value=[]), mock.patch.object(
                diag, "check_ollama", return_value={"reachable": False}
            ), mock.patch.object(diag, "get_gpu_vram", return_value={"available": False}):
                rows = diag.run_soak_monitor(
                    duration_minutes=0.0,
                    interval_seconds=10.0,
                    out_csv=out_csv,
                    max_samples=1,
                    db_path=dbp,
                    log_path=logp,
                )

            self.assertEqual(len(rows), 1)
            self.assertTrue(out_csv.is_file())
            with out_csv.open("r", encoding="utf-8") as fh:
                parsed = list(csv.DictReader(fh))
            self.assertEqual(len(parsed), 1)
            self.assertEqual(parsed[0]["berry_process_count"], "0")
            self.assertEqual(parsed[0]["log_error_lines_tail"], "0")


if __name__ == "__main__":
    unittest.main()

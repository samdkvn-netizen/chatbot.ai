#!/usr/bin/env python3
"""Kiểm thử P4 Security Hardening: P4-PRIV-01, P4-DOC-01, P4-DATA-01/02, P4-SEC-01, P4-PROC-01."""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import berry_app
from core import config, db, documents, memory, scheduler, speaker_recognition, tts


class SpeakerLogPrivacyTests(unittest.TestCase):
    """P4-PRIV-01: Không ghi transcript của Speaker OTHER/UNKNOWN vào log."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_p4_priv_"))
        self._old_db = config.DB_PATH
        self._old_hist = config.HISTORY_PATH
        self._old_cfg = config.CONFIG_PATH
        config.DB_PATH = self._tmpdir / "berry.db"
        config.HISTORY_PATH = self._tmpdir / "chat_history.json"
        config.CONFIG_PATH = self._tmpdir / "face_config.json"

    def tearDown(self) -> None:
        config.DB_PATH = self._old_db
        config.HISTORY_PATH = self._old_hist
        config.CONFIG_PATH = self._old_cfg
        for p in self._tmpdir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            self._tmpdir.rmdir()
        except OSError:
            pass

    def _make_window(self, allow_other: bool = False) -> berry_app.BerryWindow:
        win = berry_app.BerryWindow(
            {
                "voice_enabled": False,
                "idle_actions": False,
                "auto_listen": False,
                "mic_enabled": False,
                "wake_word_enabled": False,
            },
            [],
        )
        win._no_persist = True
        win._allow_other_reply = allow_other
        return win

    def test_other_and_unknown_speaker_never_log_transcript(self) -> None:
        secret_other = "Mat khau ngan hang cua toi la 987654"
        secret_unknown = "So dien thoai rieng tu 0999888777"

        for allow_other in (False, True):
            with self.subTest(allow_other=allow_other):
                win = self._make_window(allow_other=allow_other)
                win._on_submit = MagicMock()
                try:
                    with patch.object(
                        speaker_recognition, "is_owner_enrolled", return_value=True
                    ), self.assertLogs("berry_app", level=logging.INFO) as cm:
                        win._on_heard_with_speaker(
                            secret_other, speaker_recognition.SPEAKER_OTHER, 0.421
                        )
                        win._on_heard_with_speaker(
                            secret_unknown, speaker_recognition.SPEAKER_UNKNOWN, 0.712
                        )
                    joined = "\n".join(cm.output)
                    self.assertNotIn(secret_other, joined)
                    self.assertNotIn(secret_unknown, joined)
                    self.assertNotIn("987654", joined)
                    self.assertNotIn("0999888777", joined)
                    self.assertIn("score=0.421", joined)
                    self.assertIn(f"len={len(secret_other)}", joined)
                    self.assertIn("score=0.712", joined)
                    self.assertIn(f"len={len(secret_unknown)}", joined)
                finally:
                    win.close()


class DocxZipSecurityTests(unittest.TestCase):
    """P4-DOC-01: Chống Zip-Bomb và kiểm tra cấu trúc ZIP trước khi gọi docx.Document()."""

    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_p4_doc_"))
        self._old_db = config.DB_PATH
        config.DB_PATH = self._tmpdir / "docs.db"

    def tearDown(self) -> None:
        config.DB_PATH = self._old_db
        for p in self._tmpdir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            self._tmpdir.rmdir()
        except OSError:
            pass

    def _chunk_count(self, doc_id: str) -> int:
        with db.managed_connection(config.DB_PATH) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM document_chunks WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return int(row[0]) if row else 0

    def test_valid_docx_and_txt_still_work(self) -> None:
        import docx

        valid_docx = self._tmpdir / "valid.docx"
        d = docx.Document()
        d.add_heading("Báo cáo", level=1)
        d.add_paragraph("Nội dung tài liệu hợp lệ để kiểm thử P4.")
        d.save(str(valid_docx))

        ok_zip, err = documents.validate_docx_archive(valid_docx)
        self.assertTrue(ok_zip, err)

        store = documents.DocumentStore()
        rec = store.register_file(valid_docx)
        ok, _ = documents.ingest_document_to_db(rec)
        self.assertTrue(ok)
        self.assertGreater(self._chunk_count(rec.doc_id), 0)

        txt_file = self._tmpdir / "note.txt"
        txt_file.write_text("Nội dung TXT bình thường vẫn hoạt động.", encoding="utf-8")
        rec_txt = store.register_file(txt_file)
        ok_txt, _ = documents.ingest_document_to_db(rec_txt)
        self.assertTrue(ok_txt)
        self.assertGreater(self._chunk_count(rec_txt.doc_id), 0)

    def test_corrupt_zip_docx_rejected_before_python_docx(self) -> None:
        bad = self._tmpdir / "corrupt.docx"
        bad.write_bytes(b"not a zip archive" * 10)
        store = documents.DocumentStore()
        rec = store.register_file(bad)
        with patch("docx.Document") as mock_doc:
            ok, _ = documents.ingest_document_to_db(rec)
        mock_doc.assert_not_called()
        self.assertFalse(ok)
        self.assertEqual(rec.status, documents.STATUS_UNREADABLE)
        self.assertEqual(self._chunk_count(rec.doc_id), 0)

    def _mock_zip_with_infos(self, infos: list[SimpleNamespace]):
        fake_zf = MagicMock()
        fake_zf.__enter__.return_value = fake_zf
        fake_zf.__exit__.return_value = False
        fake_zf.infolist.return_value = infos
        return fake_zf

    def test_uncompressed_limit_entries_ratio_negative_and_traversal_rejected(self) -> None:
        dummy = self._tmpdir / "bomb.docx"
        dummy.write_bytes(b"PK\x03\x04placeholder")
        cases = [
            (
                "exceed_150mb",
                [SimpleNamespace(filename="word/document.xml", file_size=200 * 1024 * 1024, compress_size=10 * 1024 * 1024)],
            ),
            (
                "too_many_entries",
                [SimpleNamespace(filename=f"f{i}.xml", file_size=10, compress_size=10) for i in range(documents.MAX_DOCX_ZIP_ENTRIES + 5)],
            ),
            (
                "abnormal_ratio",
                [SimpleNamespace(filename="word/document.xml", file_size=50 * 1024 * 1024, compress_size=100 * 1024)],
            ),
            (
                "negative_size",
                [SimpleNamespace(filename="word/document.xml", file_size=-10, compress_size=10)],
            ),
            (
                "zip_traversal",
                [SimpleNamespace(filename="../../etc/evil.xml", file_size=100, compress_size=50)],
            ),
        ]
        store = documents.DocumentStore()
        for name, infos in cases:
            with self.subTest(case=name):
                rec = store.register_file(dummy)
                with patch("core.documents.zipfile.ZipFile", return_value=self._mock_zip_with_infos(infos)), patch(
                    "docx.Document"
                ) as mock_doc:
                    ok, _ = documents.ingest_document_to_db(rec)
                mock_doc.assert_not_called()
                self.assertFalse(ok)
                self.assertEqual(rec.status, documents.STATUS_UNREADABLE)
                self.assertEqual(self._chunk_count(rec.doc_id), 0)


class DataDirAndGitignoreTests(unittest.TestCase):
    """P4-DATA-01 & P4-SEC-01: DATA_DIR an toàn, script ACL và quy tắc .gitignore."""

    def test_resolve_data_dir_env_override_and_new_install(self) -> None:
        with patch.dict(os.environ, {"BERRY_DATA_DIR": str(ROOT / "custom_data")}, clear=False):
            self.assertEqual(config.resolve_data_dir(), ROOT / "custom_data")

        with patch.dict(os.environ, {"BERRY_DATA_DIR": ""}, clear=False):
            if (ROOT / "data" / "berry.db").exists():
                self.assertEqual(config.resolve_data_dir(), ROOT / "data")

        with tempfile.TemporaryDirectory(prefix="berry_new_inst_") as td:
            fake_legacy = Path(td) / "empty_legacy"
            with patch.object(config, "_LEGACY_DATA", fake_legacy), patch.dict(
                os.environ, {"BERRY_DATA_DIR": "", "LOCALAPPDATA": td}, clear=False
            ):
                resolved = config.resolve_data_dir()
                self.assertEqual(resolved, Path(td) / "BerryAI" / "data")

    def test_acl_script_present_with_whatif_and_restore(self) -> None:
        script = ROOT / "tools" / "secure_data_acl.ps1"
        self.assertTrue(script.is_file())
        content = script.read_text(encoding="utf-8")
        self.assertIn("SupportsShouldProcess", content)
        self.assertIn("RestoreInherited", content)
        self.assertIn("GetPathRoot", content)

    def test_gitignore_protects_secrets_and_keys_keeps_example(self) -> None:
        gi = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        for rule in (".env", ".env.*", "!.env.example", "*.log", "*.key", "*.bin"):
            self.assertIn(rule, gi)
        self.assertTrue(
            "data/" in gi or "data/berry.db" in gi,
            "data/ hoặc data/berry.db phải có trong .gitignore",
        )


class MciPathValidationTests(unittest.TestCase):
    """P4-PROC-01: Xác thực đường dẫn âm thanh trước khi gọi MCI."""

    def test_validate_mci_path_accepts_valid_and_rejects_bad(self) -> None:
        with tempfile.TemporaryDirectory(prefix="berry_p4_mci_") as td:
            wav = Path(td) / "ok.wav"
            wav.write_bytes(b"RIFF" + b"\x00" * 40)
            self.assertIsNotNone(tts._validate_mci_path(wav))

            exe = Path(td) / "bad.exe"
            exe.write_bytes(b"MZ")
            self.assertIsNone(tts._validate_mci_path(exe))

            missing = Path(td) / "missing.wav"
            self.assertIsNone(tts._validate_mci_path(missing))

            bad_quote = Path(td) / 'bad"quote.wav'
            with patch.object(Path, "resolve", return_value=bad_quote), patch.object(
                Path, "is_file", return_value=True
            ):
                self.assertIsNone(tts._validate_mci_path(bad_quote))

            with patch.object(tts, "_mci") as mock_mci:
                ok = tts._play_file(exe, "waveaudio", generation=None)
            self.assertFalse(ok)
            mock_mci.assert_not_called()


class PurgeForgottenMemoriesTests(unittest.TestCase):
    """P4-DATA-02: Xóa vĩnh viễn chỉ các memory inactive khi có confirm=True."""

    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_p4_purge_"))
        self._db = self._tmpdir / "berry.db"

    def tearDown(self) -> None:
        for p in self._tmpdir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            self._tmpdir.rmdir()
        except OSError:
            pass

    def test_purge_requires_confirm_and_preserves_active_and_other_tables(self) -> None:
        scheduler.init_db(self._db)
        scheduler.add_event("Lịch học", 0, "08:00", db_path=self._db)
        memory.remember("Tên mình là An", kind="identity_name", db_path=self._db)
        memory.remember("Mình thích trà sữa", kind="preference", db_path=self._db)
        self.assertEqual(memory.forget("trà sữa", db_path=self._db), 1)

        self.assertEqual(memory.purge_forgotten_memories(confirm=False, db_path=self._db), 0)
        self.assertEqual(len(memory.list_memories(active_only=False, db_path=self._db)), 2)

        removed = memory.purge_forgotten_memories(confirm=True, db_path=self._db)
        self.assertEqual(removed, 1)
        all_mems = memory.list_memories(active_only=False, db_path=self._db)
        self.assertEqual(len(all_mems), 1)
        self.assertEqual(all_mems[0]["content"], "Tên mình là An")

        with db.managed_connection(self._db) as conn:
            ev_cnt = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        self.assertEqual(ev_cnt, 1)

        ok_ic, errs = db.check_integrity(self._db)
        self.assertTrue(ok_ic, errs)

    def test_purge_rollback_on_error(self) -> None:
        memory.remember("Ký ức cũ", kind="explicit", db_path=self._db)
        memory.forget("Ký ức cũ", db_path=self._db)
        with patch("core.memory.db.write_transaction", side_effect=sqlite3.OperationalError("simulated lock")):
            removed = memory.purge_forgotten_memories(confirm=True, db_path=self._db)
        self.assertEqual(removed, 0)
        self.assertEqual(len(memory.list_memories(active_only=False, db_path=self._db)), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

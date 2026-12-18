#!/usr/bin/env python3
"""Unit tests cho Đợt 1 — Pre-Release fixes (quiet_mode/_face, Ollama 404, pypdf)."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core import behavior, config, documents, llm


class _FakeResponseError(Exception):
    def __init__(self, message: str, status_code: int = 404):
        super().__init__(message)
        self.status_code = status_code


class TestQuietModeFaceInit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_on_behavior_mode_changed_before_face_exists_does_not_raise(self):
        from app.proactive_mixin import ProactiveMixin

        class _Dummy(ProactiveMixin):
            _busy = False
            _speaking = False
            _listening = False
            _quiet_mode = True

        dummy = _Dummy()
        # Không có thuộc tính _face: không được văng AttributeError
        dummy._on_behavior_mode_changed(behavior.BehaviorMode.QUIET.value)
        dummy._on_behavior_mode_changed(behavior.BehaviorMode.RESTING.value)

    def test_berry_window_startup_with_quiet_mode_true_no_error_and_syncs_face(self):
        from berry_app import BerryWindow

        with patch("app.proactive_mixin.log.exception") as mock_log_exc:
            win = BerryWindow(
                {
                    "quiet_mode": True,
                    "voice_enabled": False,
                    "idle_actions": False,
                    "auto_listen": False,
                },
                [],
            )
            win._no_persist = True
            try:
                mock_log_exc.assert_not_called()
                self.assertTrue(win._quiet_mode)
                self.assertTrue(win._companion.quiet)
                self.assertIsNotNone(getattr(win, "_face", None))
                # Sau khi có _face, chuyển RESTING/ACTIVE phải cập nhật low_power an toàn
                win._on_behavior_mode_changed(behavior.BehaviorMode.RESTING.value)
                self.assertTrue(win._face._low_power)
                win._on_behavior_mode_changed(behavior.BehaviorMode.ACTIVE.value)
                self.assertFalse(win._face._low_power)
                mock_log_exc.assert_not_called()
            finally:
                win._scheduler.stop()
                win.close()


class TestOllamaModelNotFound404(unittest.TestCase):
    def test_ask_model_404_reports_pull_command_without_retry(self):
        calls = {"n": 0}

        def fake_call(*args, **kwargs):
            calls["n"] += 1
            raise _FakeResponseError(
                f"model '{config.MODEL}' not found (status code: 404)",
                status_code=404,
            )

        with (
            patch.object(llm, "OLLAMA_OK", True),
            patch.object(llm, "_call_ollama", side_effect=fake_call),
            patch.object(llm, "ensure_ollama_running") as mock_ensure,
        ):
            emotion, reply = llm.ask_model("Chào bạn", [])

        self.assertEqual(calls["n"], 1)
        mock_ensure.assert_not_called()
        self.assertEqual(emotion, "lo_lang")
        self.assertIn(f"ollama pull {config.MODEL}", reply)
        self.assertTrue(llm.is_error_reply(reply))

    def test_ask_model_stream_404_reports_pull_command_without_retry(self):
        calls = {"n": 0}

        class MissingModelClient:
            def chat(self, **kwargs):
                calls["n"] += 1
                raise _FakeResponseError(
                    f"model '{config.MODEL}' not found (status code: 404)",
                    status_code=404,
                )

        received: list[str] = []
        with (
            patch.object(llm, "OLLAMA_OK", True),
            patch.object(llm, "_CLIENT", MissingModelClient()),
            patch.object(llm, "ensure_ollama_running") as mock_ensure,
        ):
            emotion, reply = llm.ask_model_stream(
                "Chào bạn", [], on_content=received.append
            )

        self.assertEqual(calls["n"], 1)
        mock_ensure.assert_not_called()
        self.assertEqual(emotion, "lo_lang")
        self.assertIn(f"ollama pull {config.MODEL}", reply)
        self.assertEqual("".join(received), reply)
        self.assertTrue(llm.is_error_reply(reply))


class TestPypdfDocumentIngestion(unittest.TestCase):
    def setUp(self):
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_pypdf_test_"))
        self._old_db = config.DB_PATH
        config.DB_PATH = self._tmpdir / "berry.db"
        documents.reset_document_db_cache()

    def tearDown(self):
        documents.reset_document_db_cache()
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

    def _make_blank_pdf(self, path: Path) -> None:
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=300, height=300)
        with path.open("wb") as fh:
            writer.write(fh)

    def test_invalid_pdf_marked_unreadable(self):
        bad_pdf = self._tmpdir / "broken.pdf"
        bad_pdf.write_bytes(b"not a valid pdf")
        store = documents.DocumentStore()
        rec = store.register_file(str(bad_pdf))
        ok, msg = documents.ingest_document_to_db(rec)
        self.assertFalse(ok)
        self.assertEqual(rec.status, documents.STATUS_UNREADABLE)
        self.assertEqual(msg, documents.UNREADABLE_REPLY)

    def test_encrypted_pdf_marked_unreadable(self):
        from pypdf import PdfWriter

        enc_pdf = self._tmpdir / "secret.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.encrypt("topsecret")
        with enc_pdf.open("wb") as fh:
            writer.write(fh)

        store = documents.DocumentStore()
        rec = store.register_file(str(enc_pdf))
        ok, msg = documents.ingest_document_to_db(rec)
        self.assertFalse(ok)
        self.assertEqual(rec.status, documents.STATUS_UNREADABLE)
        self.assertEqual(msg, documents.UNREADABLE_REPLY)

    def test_blank_pdf_without_ocr_reports_scanned_message(self):
        blank_pdf = self._tmpdir / "scan.pdf"
        self._make_blank_pdf(blank_pdf)
        store = documents.DocumentStore()
        rec = store.register_file(str(blank_pdf))
        with patch.object(
            documents,
            "check_ocr_available",
            return_value=(False, "", "Chưa cài Tesseract."),
        ):
            ok, msg = documents.ingest_document_to_db(rec)
        self.assertFalse(ok)
        self.assertEqual(rec.status, documents.STATUS_UNREADABLE)
        self.assertIn("PDF scan", msg)

    def test_ocr_pdf_page_uses_embedded_page_images(self):
        from PIL import Image

        img = Image.new("RGB", (32, 32), color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img.close()
        fake_page = SimpleNamespace(
            images=[SimpleNamespace(image=None, data=buf.getvalue())]
        )
        fake_pytesseract = MagicMock()
        fake_pytesseract.image_to_string.return_value = "Nội dung OCR tiếng Việt"
        with patch.dict(sys.modules, {"pytesseract": fake_pytesseract}):
            text = documents._ocr_pdf_page(fake_page, "vie+eng")
        self.assertEqual(text, "Nội dung OCR tiếng Việt")
        fake_pytesseract.image_to_string.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Kiểm thử tính toàn vẹn Memory, SQLite và bảo mật Voiceprint."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from core import config, db, memory, scheduler, speaker_recognition
from core.speech_model import SAMPLE_RATE


def _make_voice_pcm(f0_hz: float, duration_sec: float = 1.4, seed: int = 1) -> bytes:
    """Tạo tín hiệu giọng nói tổng hợp giàu hài âm để kiểm thử MFCC + F0."""
    rng = np.random.default_rng(seed)
    n = int(SAMPLE_RATE * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 10):
        amp = 1.0 / (k ** 0.9)
        sig += amp * np.sin(2.0 * np.pi * f0_hz * k * t + rng.uniform(0, 2 * np.pi))
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.5 * t)
    sig = sig * env
    sig = sig / (np.max(np.abs(sig)) + 1e-8) * 0.45
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


class TestMemoryAndSQLite(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_mem_sql_test_"))
        self._db_path = self._tmpdir / "berry.db"
        self._old_db = config.DB_PATH
        self._old_enabled = config.MEMORY_DB_ENABLED
        config.DB_PATH = self._db_path
        config.MEMORY_DB_ENABLED = True

    def tearDown(self) -> None:
        config.DB_PATH = self._old_db
        config.MEMORY_DB_ENABLED = self._old_enabled
        for root, dirs, files in os.walk(self._tmpdir, topdown=False):
            for name in files:
                try:
                    Path(root, name).unlink()
                except OSError:
                    pass
            for name in dirs:
                try:
                    Path(root, name).rmdir()
                except OSError:
                    pass
        try:
            self._tmpdir.rmdir()
        except OSError:
            pass

    def test_sqlite_pragmas_wal_fk_busy_timeout(self) -> None:
        memory.init_memory_db(self._db_path)
        with db.managed_connection(self._db_path) as conn:
            journal = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            fk = int(conn.execute("PRAGMA foreign_keys").fetchone()[0])
            busy = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
        self.assertEqual(journal, "wal")
        self.assertEqual(fk, 1)
        self.assertGreaterEqual(busy, 10000)

        sconn = scheduler.connect(self._db_path)
        try:
            self.assertEqual(int(sconn.execute("PRAGMA foreign_keys").fetchone()[0]), 1)
            self.assertGreaterEqual(int(sconn.execute("PRAGMA busy_timeout").fetchone()[0]), 10000)
        finally:
            sconn.close()

    def test_create_read_update_memory(self) -> None:
        mid = memory.remember("Tên mình là An", kind="identity_name", db_path=self._db_path)
        self.assertGreater(mid, 0)
        rows = memory.list_memories(active_only=True, db_path=self._db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["content"], "Tên mình là An")

        ok = memory.update_memory(mid, "Tên mình là Bình", confidence=0.95, db_path=self._db_path)
        self.assertTrue(ok)
        rows = memory.list_memories(active_only=True, db_path=self._db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["content"], "Tên mình là Bình")
        self.assertAlmostEqual(rows[0]["confidence"], 0.95, places=2)

    def test_deduplication_exact_vs_different_meaning(self) -> None:
        id1 = memory.remember("Mình tên là Minh", kind="identity_name", db_path=self._db_path)
        id2 = memory.remember("  mình tên là minh. ", kind="identity_name", db_path=self._db_path)
        self.assertEqual(id1, id2)
        active = memory.list_memories(active_only=True, db_path=self._db_path)
        self.assertEqual(len(active), 1)

        p1 = memory.remember("Mình thích cà phê", kind="preference", db_path=self._db_path)
        p2 = memory.remember("Mình thích cà phê sữa", kind="preference", db_path=self._db_path)
        self.assertNotEqual(p1, p2)
        prefs = [r for r in memory.list_memories(active_only=True, db_path=self._db_path) if r["kind"] == "preference"]
        self.assertEqual(len(prefs), 2)

    def test_pinned_memory_protection_and_pruning(self) -> None:
        pinned_id = memory.remember(
            "Mình đang học Python",
            kind="study",
            source="explicit",
            pinned=True,
            db_path=self._db_path,
        )
        res_id = memory.remember(
            "Mình đang học Java",
            kind="study",
            source="inferred",
            db_path=self._db_path,
        )
        self.assertEqual(res_id, pinned_id)
        active = memory.list_memories(active_only=True, db_path=self._db_path)
        self.assertEqual(len(active), 1)
        self.assertIn("Python", active[0]["content"])

        self.assertEqual(memory.forget("Python", db_path=self._db_path), 0)
        self.assertEqual(len(memory.list_memories(active_only=True, db_path=self._db_path)), 1)

        old_temp_id = memory.remember("Hôm nay trời mưa", kind="temporary", db_path=self._db_path)
        old_pinned_temp = memory.remember(
            "Sự kiện quan trọng cần nhớ", kind="event", pinned=True, db_path=self._db_path
        )
        old_ts = (datetime.now() - timedelta(days=120)).isoformat(timespec="seconds")
        with db.write_transaction(self._db_path) as conn:
            conn.execute(
                "UPDATE memories SET updated_at = ? WHERE id IN (?, ?)",
                (old_ts, old_temp_id, old_pinned_temp),
            )

        pruned = memory.prune_old_memories(max_age_days=90, db_path=self._db_path)
        self.assertEqual(pruned, 1)
        active_ids = {r["id"] for r in memory.list_memories(active_only=True, db_path=self._db_path)}
        self.assertNotIn(old_temp_id, active_ids)
        self.assertIn(old_pinned_temp, active_ids)
        self.assertIn(pinned_id, active_ids)

    def test_transaction_rollback_on_error(self) -> None:
        memory.init_memory_db(self._db_path)
        memory.remember("Dữ liệu an toàn", kind="explicit", db_path=self._db_path)
        with self.assertRaises(RuntimeError):
            with db.write_transaction(self._db_path) as conn:
                conn.execute(
                    "INSERT INTO memories (kind, subject, content, content_norm, created_at, updated_at) "
                    "VALUES ('explicit', 's_err', 'Sẽ bị rollback', 'sẽ bị rollback', '2026-01-01', '2026-01-01')"
                )
                raise RuntimeError("Mô phỏng lỗi ghi giữa transaction")

        rows = memory.list_memories(active_only=False, db_path=self._db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["content"], "Dữ liệu an toàn")

    def test_concurrent_writes_no_duplicates_no_lock_errors(self) -> None:
        memory.init_memory_db(self._db_path)
        errors: list[Exception] = []
        ids: list[int] = []
        lock = threading.Lock()

        def worker(i: int) -> None:
            try:
                mid = memory.remember(
                    "Mình tên là Khiêm",
                    kind="identity_name",
                    db_path=self._db_path,
                )
                memory.remember(
                    f"Mình thích món số {i}",
                    kind="preference",
                    subject=f"so_thich:mon_{i}",
                    db_path=self._db_path,
                )
                with lock:
                    ids.append(mid)
            except Exception as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(set(ids)), 1)
        active = memory.list_memories(active_only=True, db_path=self._db_path)
        name_rows = [r for r in active if r["subject"] == "ten"]
        self.assertEqual(len(name_rows), 1)
        self.assertEqual(len(active), 7)

    def test_backup_and_restore(self) -> None:
        memory.remember("Tên mình là Lan", kind="identity_name", db_path=self._db_path)
        backup_file = db.backup_db(self._db_path)
        self.assertTrue(backup_file.is_file())

        memory.remember("Tên mình là Hùng", kind="identity_name", db_path=self._db_path)
        self.assertIn("Hùng", memory.list_memories(active_only=True, db_path=self._db_path)[0]["content"])

        self.assertTrue(db.restore_db(backup_file, self._db_path))
        restored = memory.list_memories(active_only=True, db_path=self._db_path)
        self.assertEqual(len(restored), 1)
        self.assertIn("Lan", restored[0]["content"])

        ok, errs = db.check_integrity(self._db_path)
        self.assertTrue(ok, errs)

    def test_migration_from_v1_preserves_data_and_deduplicates_softly(self) -> None:
        conn = sqlite3.connect(str(self._db_path))
        conn.execute(
            """
            CREATE TABLE memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT DEFAULT 'fact',
                subject TEXT DEFAULT '',
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                source TEXT DEFAULT 'explicit',
                confidence REAL DEFAULT 1.0,
                active INTEGER DEFAULT 1
            )
            """
        )
        conn.execute(
            "INSERT INTO memories (kind, subject, content, created_at, updated_at, source, confidence, active) "
            "VALUES ('study', 'hoc', 'Mình đang học Python, khó quá', '2026-12-09T10:43:24', '2026-12-09T10:43:24', 'inferred', 1.0, 1)"
        )
        conn.execute(
            "INSERT INTO memories (kind, subject, content, created_at, updated_at, source, confidence, active) "
            "VALUES ('study', 'hoc', 'Mình đang học Python, khó quá', '2026-12-09T10:45:20', '2026-12-09T10:45:20', 'inferred', 1.0, 1)"
        )
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
        conn.close()

        memory.init_memory_db(self._db_path)

        backups = list((self._tmpdir / "backups").glob("berry_*.db"))
        self.assertGreaterEqual(len(backups), 1)

        with db.managed_connection(self._db_path) as conn:
            ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
        self.assertEqual(ver, memory.MEMORY_VERSION)
        all_rows = memory.list_memories(active_only=False, db_path=self._db_path)
        active_rows = memory.list_memories(active_only=True, db_path=self._db_path)
        self.assertEqual(len(all_rows), 2)
        self.assertEqual(len(active_rows), 1)
        self.assertEqual(active_rows[0]["id"], 2)


class TestVoiceprintSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_vp_sec_test_"))
        self._vp_path = self._tmpdir / "owner_voiceprint.bin"
        self._owner_pcm_1 = _make_voice_pcm(145.0, seed=11)
        self._owner_pcm_2 = _make_voice_pcm(147.0, seed=12)
        self._owner_pcm_3 = _make_voice_pcm(143.0, seed=13)
        self._other_pcm = _make_voice_pcm(320.0, seed=99)

    def tearDown(self) -> None:
        for path in self._tmpdir.glob("*"):
            try:
                path.unlink()
            except OSError:
                pass
        try:
            self._tmpdir.rmdir()
        except OSError:
            pass

    def _owner_embeddings(self) -> list[np.ndarray]:
        embs = []
        for pcm in (self._owner_pcm_1, self._owner_pcm_2, self._owner_pcm_3):
            emb, n_voiced = speaker_recognition.extract_voiceprint(pcm)
            self.assertIsNotNone(emb)
            self.assertGreaterEqual(n_voiced, 14)
            embs.append(emb)
        return embs

    def test_encrypt_decrypt_verify_and_no_plaintext_or_xor(self) -> None:
        embs = self._owner_embeddings()
        mgr = speaker_recognition.SpeakerProfileManager(self._vp_path)
        self.assertTrue(mgr.save_samples(embs))
        self.assertTrue(self._vp_path.is_file())
        self.assertTrue(mgr.key_path.is_file())

        blob = self._vp_path.read_bytes()
        self.assertIn(blob[:4], (b"BVP2", b"BDP2"))
        self.assertNotIn(b"centroid", blob)
        self.assertNotIn(b"samples", blob)
        self.assertNotEqual(blob[:4], b"BXR1")
        self.assertNotEqual(blob[:4], b"BFN1")

        key_blob = mgr.key_path.read_bytes()
        self.assertTrue(key_blob.startswith(b"BKDP"))

        mgr2 = speaker_recognition.SpeakerProfileManager(self._vp_path)
        self.assertTrue(mgr2.is_enrolled)
        self.assertEqual(mgr2.sample_count, 3)
        self.assertIsNone(mgr2.last_error)

        label_owner, score_owner = mgr2.verify_pcm(self._owner_pcm_1)
        self.assertEqual(label_owner, speaker_recognition.SPEAKER_OWNER)
        self.assertGreaterEqual(score_owner, config.SPEAKER_OWNER_THRESHOLD)

        label_other, score_other = mgr2.verify_pcm(self._other_pcm)
        self.assertNotEqual(label_other, speaker_recognition.SPEAKER_OWNER)
        self.assertLess(score_other, score_owner)

        self.assertTrue(mgr2.delete_profile())
        self.assertFalse(self._vp_path.exists())
        self.assertFalse(mgr2.key_path.exists())

    def test_missing_key_handled_gracefully(self) -> None:
        embs = self._owner_embeddings()
        mgr = speaker_recognition.SpeakerProfileManager(self._vp_path)
        self.assertTrue(mgr.save_samples(embs))
        orig_bytes = self._vp_path.read_bytes()

        mgr.key_path.unlink()
        mgr2 = speaker_recognition.SpeakerProfileManager(self._vp_path)
        self.assertFalse(mgr2.is_enrolled)
        self.assertEqual(mgr2.last_error, "missing_key")
        self.assertEqual(self._vp_path.read_bytes(), orig_bytes)

    def test_corrupted_ciphertext_handled_gracefully(self) -> None:
        embs = self._owner_embeddings()
        mgr = speaker_recognition.SpeakerProfileManager(self._vp_path)
        self.assertTrue(mgr.save_samples(embs))

        tampered = bytearray(self._vp_path.read_bytes())
        tampered[-1] ^= 0xFF
        self._vp_path.write_bytes(bytes(tampered))

        mgr2 = speaker_recognition.SpeakerProfileManager(self._vp_path)
        self.assertFalse(mgr2.is_enrolled)
        self.assertEqual(mgr2.last_error, "corrupted_data")

    def test_legacy_migration_bfn1_bxr1_and_raw_npz(self) -> None:
        embs = self._owner_embeddings()
        mat = np.vstack(embs).astype(np.float32)
        centroid = np.mean(mat, axis=0)
        centroid = centroid / float(np.linalg.norm(centroid))
        buf = io.BytesIO()
        np.savez_compressed(buf, centroid=centroid, samples=mat)
        raw_npz = buf.getvalue()

        legacy_cases: list[tuple[str, bytes]] = [("RAW_NPZ", raw_npz)]
        xor_key = hashlib.sha256(speaker_recognition._legacy_machine_fernet_key()).digest()
        bxr1 = b"BXR1" + bytes(b ^ xor_key[i % len(xor_key)] for i, b in enumerate(raw_npz))
        legacy_cases.append(("BXR1", bxr1))
        try:
            from cryptography.fernet import Fernet

            bfn1 = b"BFN1" + Fernet(speaker_recognition._legacy_machine_fernet_key()).encrypt(raw_npz)
            legacy_cases.append(("BFN1", bfn1))
        except ImportError:
            pass

        for name, legacy_blob in legacy_cases:
            with self.subTest(legacy=name):
                vp = self._tmpdir / f"legacy_{name}.bin"
                vp.write_bytes(legacy_blob)
                mgr = speaker_recognition.SpeakerProfileManager(vp)
                self.assertTrue(mgr.is_enrolled)
                self.assertIn(mgr.storage_format, ("BVP2", "BDP2"))
                self.assertTrue(vp.read_bytes().startswith((b"BVP2", b"BDP2")))
                self.assertTrue(mgr.key_path.is_file())
                baks = list(self._tmpdir.glob(f"legacy_{name}.bin.legacy.*.bak"))
                self.assertGreaterEqual(len(baks), 1)
                self.assertEqual(baks[0].read_bytes(), legacy_blob)
                label, _ = mgr.verify_pcm(self._owner_pcm_1)
                self.assertEqual(label, speaker_recognition.SPEAKER_OWNER)

    def test_no_voiceprint_data_in_logs(self) -> None:
        embs = self._owner_embeddings()
        records: list[str] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(self.format(record))

        handler = _Capture()
        logger = logging.getLogger("core.speaker_recognition")
        logger.addHandler(handler)
        try:
            mgr = speaker_recognition.SpeakerProfileManager(self._vp_path)
            mgr.save_samples(embs)
            mgr.verify_pcm(self._owner_pcm_1)
            mgr.key_path.unlink()
            speaker_recognition.SpeakerProfileManager(self._vp_path)
        finally:
            logger.removeHandler(handler)

        joined = "\n".join(records)
        self.assertNotIn("centroid", joined)
        self.assertNotIn("BKDP", joined)
        self.assertNotIn("BVP2", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Prove the new regression tests actually catch the original bug.

Restores the OLD behaviour *at runtime only* (monkeypatch, source untouched)
and confirms the tests fail.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tempfile

from face import chat_appearance

chat_appearance.CONFIG_PATH = Path(tempfile.mkdtemp()) / "cfg.json"

from face.chat_window import _ChatMessageList, _BubbleLabel

# --- restore OLD scroll behaviour: defer one turn, use stale maximum
_orig_schedule = _ChatMessageList.schedule_scroll_bottom


def old_schedule(self, enable: bool = True):
    from PySide6.QtCore import QTimer
    QTimer.singleShot(0, self, self.scroll_to_bottom)


_ChatMessageList.schedule_scroll_bottom = old_schedule
_ChatMessageList._on_range_changed = lambda self, mn, mx: None

# --- restore OLD label behaviour: cache never invalidated
_orig_settext = _BubbleLabel.setText


def old_settext(self, text):
    from PySide6.QtWidgets import QLabel
    QLabel.setText(self, text)      # bypass invalidation


_BubbleLabel.setText = old_settext


from tests.test_chat_stream_scroll import (  # noqa: E402
    TestStreamingAutoScroll,
    TestBubbleLabelCacheInvalidation,
)

loader = unittest.TestLoader()
suite = unittest.TestSuite()
suite.addTests(loader.loadTestsFromTestCase(TestStreamingAutoScroll))
suite.addTests(loader.loadTestsFromTestCase(TestBubbleLabelCacheInvalidation))

result = unittest.TextTestRunner(verbosity=1).run(suite)
print(f"\nWith the old behaviour restored: failures={len(result.failures)} "
      f"errors={len(result.errors)} of {result.testsRun}")
for test, _ in result.failures + result.errors:
    print("  CAUGHT:", test.id().split(".")[-1])

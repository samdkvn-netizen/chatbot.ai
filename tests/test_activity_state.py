import unittest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.state import ActivityState, EmotionState, ActivityStateManager


class TestActivityState(unittest.TestCase):
    def setUp(self):
        self.m = ActivityStateManager()

    def test_idle_to_thinking(self):
        self.assertTrue(self.m.request_activity(ActivityState.THINKING))
        self.assertEqual(self.m.activity, ActivityState.THINKING)

    def test_thinking_to_speaking(self):
        self.m.request_activity(ActivityState.THINKING)
        self.assertTrue(self.m.request_activity(ActivityState.SPEAKING))
        self.assertEqual(self.m.activity, ActivityState.SPEAKING)

    def test_speaking_to_idle(self):
        self.m.request_activity(ActivityState.THINKING)
        self.m.request_activity(ActivityState.SPEAKING)
        self.assertTrue(self.m.request_activity(ActivityState.IDLE))
        self.assertEqual(self.m.activity, ActivityState.IDLE)

    def test_invalid_transition(self):
        self.m.request_activity(ActivityState.THINKING)
        self.assertFalse(self.m.request_activity(ActivityState.LISTENING))

    def test_error_fallback(self):
        self.m.request_activity(ActivityState.THINKING)
        self.m.force_activity(ActivityState.ERROR)
        self.m.fallback_after_error()
        self.assertEqual(self.m.activity, ActivityState.IDLE)
        self.assertEqual(self.m.emotion, EmotionState.NEUTRAL)

    def test_emotion_independent(self):
        self.m.set_emotion_state(EmotionState.HAPPY)
        self.m.request_activity(ActivityState.THINKING)
        self.assertEqual(self.m.emotion, EmotionState.HAPPY)
        self.assertEqual(self.m.activity, ActivityState.THINKING)

    def test_thinking_to_idle_on_error(self):
        self.m.request_activity(ActivityState.THINKING)
        self.m.force_activity(ActivityState.IDLE)
        self.assertEqual(self.m.activity, ActivityState.IDLE)


if __name__ == "__main__":
    unittest.main()
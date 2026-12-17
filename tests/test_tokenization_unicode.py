"""Kiểm thử tokenization đa ngôn ngữ cho truy xuất tài liệu.

Trước đây ``_tokenize`` chỉ giữ ``[a-z0-9]`` nên toàn bộ chữ Cyrillic (tiếng
Nga) bị xóa khi lập chỉ mục/tìm kiếm. Các test dưới đây khóa hành vi mới:
giữ chữ Unicode, vẫn bỏ dấu tiếng Việt như cũ, và không phá dấu câu/khoảng
trắng/từ có dấu nối.
"""

from __future__ import annotations

import unittest

from core import documents


class TokenizeUnicodeTests(unittest.TestCase):
    def test_vietnamese_tokens_preserved(self):
        text = "Doanh thu quý 1 là 100 triệu."
        tokens = documents._tokenize(text)
        for expected in ("doanh", "thu", "quy", "trieu", "100"):
            self.assertIn(expected, tokens)
        self.assertEqual(text, "Doanh thu quý 1 là 100 triệu.")

    def test_russian_tokens_preserved(self):
        tokens = documents._tokenize("Крайний срок проекта 20 декабря")
        self.assertGreaterEqual(len(tokens), 4)
        for expected in ("срок", "проекта", "декабря"):
            self.assertIn(expected, tokens)
        self.assertIn("20", tokens)
        self.assertTrue(any(any("а" <= ch <= "я" for ch in t) for t in tokens))

    def test_mixed_vietnamese_english_russian(self):
        tokens = documents._tokenize(
            "Doanh thu quý 1 là 100 triệu. Отчёт готов. Revenue is good."
        )
        for expected in ("doanh", "thu", "trieu", "готов", "revenue", "good"):
            self.assertIn(expected, tokens)

    def test_punctuation_whitespace_and_hyphen(self):
        tokens = documents._tokenize("hello-world,\n\tdon't  test 100%!")
        for expected in ("hello", "world", "don", "test", "100"):
            self.assertIn(expected, tokens)
        self.assertNotIn("", tokens)

    def test_underscore_is_not_a_token(self):
        self.assertEqual(documents._tokenize("foo_bar __ baz"), ["foo", "bar", "baz"])

    def test_expand_query_terms_keeps_russian_core(self):
        core, _ = documents.expand_query_terms("Отчёт о продажах за квартал")
        self.assertGreaterEqual(len(core), 3)
        self.assertTrue(any("а" <= ch <= "я" for token in core for ch in token))

    def test_vietnamese_synonym_expansion_unchanged(self):
        core, expanded = documents.expand_query_terms("doanh thu quý 1")
        self.assertIn("doanh", core)
        self.assertIn("loi nhuan", expanded)


if __name__ == "__main__":
    unittest.main(verbosity=2)

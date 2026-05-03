import sys
import types
import unittest
from unittest.mock import patch

from brain import chat


class ChatContextTests(unittest.TestCase):
    def test_build_context_skips_stale_note_and_keeps_other_matches(self):
        recorded = {}

        def fake_search(query, top_k=3):
            recorded["query"] = query
            recorded["top_k"] = top_k
            return ["Projects Ideas\\idea 2.md", "Learning\\JAVASCRIPT.md"]

        fake_semantic_search = types.SimpleNamespace(search=fake_search)

        with patch.dict(sys.modules, {"brain.semantic_search": fake_semantic_search}):
            with patch.object(chat, "mcp_read_note") as mock_read_note:
                mock_read_note.side_effect = [
                    RuntimeError("404"),
                    {"content": "Readable note content."},
                ]
                with patch.object(chat, "update_learning"):
                    with patch.object(chat, "get_learning_hint", return_value="reviewing"):
                        with patch.object(chat, "web_search") as mock_web_search:
                            context_block, learning_hint = chat.build_context_block("tell me about javascript")

        self.assertEqual(recorded["query"], "tell me about javascript")
        self.assertEqual(recorded["top_k"], chat.SEARCH_RESULT_BUFFER)
        self.assertIn("USER KNOWLEDGE", context_block)
        self.assertIn("Readable note content.", context_block)
        self.assertEqual(learning_hint, "reviewing")
        mock_web_search.assert_not_called()

    def test_build_context_uses_web_fallback_when_no_notes_are_readable(self):
        fake_semantic_search = types.SimpleNamespace(
            search=lambda query, top_k=3: ["Projects Ideas\\idea 2.md"]
        )

        with patch.dict(sys.modules, {"brain.semantic_search": fake_semantic_search}):
            with patch.object(chat, "mcp_read_note", side_effect=RuntimeError("404")):
                with patch.object(chat, "update_learning"):
                    with patch.object(chat, "get_learning_hint", return_value="new topic"):
                        with patch.object(chat, "web_search", return_value=["Web fallback context."]) as mock_web_search:
                            context_block, learning_hint = chat.build_context_block("what is mcp")

        self.assertIn("EXTERNAL KNOWLEDGE", context_block)
        self.assertIn("Web fallback context.", context_block)
        self.assertEqual(learning_hint, "new topic")
        mock_web_search.assert_called_once_with("what is mcp", k=2)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from data_collection.terminal import RESET, heading, success


class FakeStream:
    def __init__(self, interactive: bool) -> None:
        self.interactive = interactive

    def isatty(self) -> bool:
        return self.interactive


class TerminalFormattingTests(unittest.TestCase):
    def test_interactive_styles_always_reset(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(heading("Title", stream=FakeStream(True)).endswith(RESET))

    def test_redirected_and_no_color_output_is_plain(self) -> None:
        self.assertEqual(success("done", stream=FakeStream(False)), "done")
        with patch.dict(os.environ, {"NO_COLOR": "1"}, clear=True):
            self.assertEqual(success("done", stream=FakeStream(True)), "done")


if __name__ == "__main__":
    unittest.main()

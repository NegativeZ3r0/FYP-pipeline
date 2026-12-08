"""Unit tests for PR unified diff parsing and C/C++ line-range extraction."""

from __future__ import annotations

import unittest

from agentic_sast.diff_parser import is_cpp_file, parse_unified_diff, to_modified_lines_map

MULTI_HUNK_DIFF = """diff --git a/src/net/parser.cpp b/src/net/parser.cpp
index a1b2c3d..d4e5f6a 100644
--- a/src/net/parser.cpp
+++ b/src/net/parser.cpp
@@ -10,2 +10,3 @@ void parse_msg(const char *src) {
-    char buf[32];
-    strncpy(buf, src, sizeof(buf) - 1);
+    char buf[16];
+    strcpy(buf, src);
+    log_msg(buf);
@@ -42,1 +43,0 @@ int check_len(int n) {
-    if (n < 0) return -1;
diff --git a/include/types.hpp b/include/types.hpp
index 1111111..2222222 100644
--- a/include/types.hpp
+++ b/include/types.hpp
@@ -5,0 +6,2 @@ struct Frame {
+    char *ptr;
+    size_t len;
diff --git a/src/deleted.c b/src/deleted.c
deleted file mode 100644
--- a/src/deleted.c
+++ /dev/null
@@ -1,4 +0,0 @@
-int old_fn() { return 0; }
diff --git a/docs/notes.md b/docs/notes.md
--- a/docs/notes.md
+++ b/docs/notes.md
@@ -1,0 +2,1 @@
+Not a C/C++ file
"""


class TestDiffParser(unittest.TestCase):
    def test_cpp_extension_filter(self) -> None:
        for ext in (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".CPP"):
            self.assertTrue(is_cpp_file(f"src/file{ext}"))
        for ext in (".py", ".md", ".txt", ".java", ".rs"):
            self.assertFalse(is_cpp_file(f"src/file{ext}"))

    def test_multi_hunk_extraction_and_filtering(self) -> None:
        diffs = parse_unified_diff(MULTI_HUNK_DIFF)
        self.assertEqual(set(diffs.keys()), {"src/net/parser.cpp", "include/types.hpp"})

        lines_map = to_modified_lines_map(diffs)
        # Hunk 1 adds lines 10, 11, 12; Hunk 2 is a pure deletion anchored at line 43
        self.assertEqual(lines_map["src/net/parser.cpp"], {10, 11, 12, 43})
        self.assertEqual(lines_map["include/types.hpp"], {6, 7})

    def test_format_diff_for_function_range(self) -> None:
        diffs = parse_unified_diff(MULTI_HUNK_DIFF)
        snippet = diffs["src/net/parser.cpp"].format_diff_for_range(8, 20)
        self.assertIn("+    strcpy(buf, src);", snippet)
        self.assertNotIn("if (n < 0)", snippet)


if __name__ == "__main__":
    unittest.main()

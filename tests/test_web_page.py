"""Checks on the page's HTML and CSS (piece 2 of step 31). They read the real files in paper_search/web/."""
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

from paper_search.rag_prompt import MAX_QUESTION_CHARS
from paper_search.sessions import IDLE_SECONDS, MAX_AGE_SECONDS
from paper_search.upload_check import ALLOWED_TYPES, MAX_FILE_BYTES, MAX_FILES, MAX_TOTAL_BYTES

WEB = Path(__file__).resolve().parent.parent / "paper_search" / "web"
HTML = (WEB / "index.html").read_text(encoding="utf-8")
CSS = (WEB / "app.css").read_text(encoding="utf-8")

# Every id that app.js looks up. If one is renamed or removed here, the page breaks, so this list is the contract.
JS_IDS = ["lede", "tab-papers", "tab-files", "panel-papers", "panel-files", "papers-form", "papers-q", "papers-note",
          "examples", "papers-out", "files-setup", "files-notice", "consent", "file-input", "file-list", "upload-btn",
          "files-status", "files-ready", "ready-line", "files-form", "files-q", "end-btn", "session-clock", "files-out"]


class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.elements = []          # (tag, {attr: value})
        self.text = []
        self.open_script_has_body = False
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, {k: (v if v is not None else "") for k, v in attrs}))
        self._in_script = tag == "script"

    def handle_endtag(self, tag):
        self._in_script = False

    def handle_data(self, data):
        if self._in_script and data.strip():
            self.open_script_has_body = True
        self.text.append(data)


page = Page()
page.feed(HTML)
ELEMENTS = page.elements
TEXT = " ".join(" ".join(page.text).split())


def by_id(identifier):
    return next(attrs for _, attrs in ELEMENTS if attrs.get("id") == identifier)


def luminance(colour):
    colour = colour.lstrip("#")
    r, g, b = [int(colour[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast(a, b):
    high, low = sorted([luminance(a), luminance(b)], reverse=True)
    return (high + 0.05) / (low + 0.05)


def colours():
    return dict(re.findall(r"--([a-z-]+):\s*(#[0-9a-fA-F]{6})", CSS))


class HtmlSafetyTests(unittest.TestCase):
    def test_no_inline_script_style_or_handler_and_nothing_embedded(self):
        tags = [tag for tag, _ in ELEMENTS]
        for banned in ("style", "iframe", "object", "embed", "base", "meta http-equiv"):
            self.assertNotIn(banned, tags)
        self.assertFalse(page.open_script_has_body)
        for tag, attrs in ELEMENTS:
            for name in attrs:
                self.assertFalse(name.startswith("on"), (tag, name))
                self.assertNotEqual(name, "style", tag)
                self.assertNotEqual(name, "srcdoc", tag)
        self.assertFalse(any(tag == "form" and "action" in attrs for tag, attrs in ELEMENTS))

    def test_the_only_outside_references_are_our_own_two_files(self):
        references = [attrs[name] for _, attrs in ELEMENTS for name in ("src", "href") if name in attrs]
        self.assertEqual(sorted(references), ["#main", "/app.css", "/app.js", "data:,"])
        self.assertNotIn("http://", HTML)
        self.assertNotIn("https://", HTML)

    def test_the_script_is_deferred_and_external(self):
        script = next(attrs for tag, attrs in ELEMENTS if tag == "script")
        self.assertEqual(script, {"src": "/app.js", "defer": ""})

    def test_it_is_a_complete_document_in_english_for_phones_too(self):
        self.assertTrue(HTML.lstrip().lower().startswith("<!doctype html>"))
        self.assertEqual(next(a for t, a in ELEMENTS if t == "html")["lang"], "en")
        viewport = next(a for t, a in ELEMENTS if t == "meta" and a.get("name") == "viewport")
        self.assertEqual(viewport["content"], "width=device-width, initial-scale=1")
        self.assertEqual(next(a for t, a in ELEMENTS if t == "meta" and "charset" in a)["charset"], "utf-8")
        self.assertIn("<title>Paper search</title>", HTML)


class HtmlStructureTests(unittest.TestCase):
    def test_ids_are_unique_and_the_scripts_ids_all_exist(self):
        ids = [attrs["id"] for _, attrs in ELEMENTS if "id" in attrs]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([i for i in JS_IDS if i not in ids], [])

    def test_every_reference_between_elements_points_somewhere(self):
        ids = {attrs["id"] for _, attrs in ELEMENTS if "id" in attrs}
        for tag, attrs in ELEMENTS:
            for name in ("aria-controls", "aria-labelledby", "aria-describedby", "for"):
                if name in attrs:
                    for target in attrs[name].split():
                        self.assertIn(target, ids, (tag, name, target))
        self.assertIn("main", ids)          # the skip link

    def test_every_button_has_an_explicit_type(self):
        for tag, attrs in ELEMENTS:
            if tag == "button":
                self.assertIn(attrs.get("type"), ("button", "submit"), attrs)

    def test_every_field_has_a_label(self):
        labelled = {attrs["for"] for tag, attrs in ELEMENTS if tag == "label" and "for" in attrs}
        for tag, attrs in ELEMENTS:
            if tag == "input" and attrs.get("type") in ("text",):
                self.assertIn(attrs["id"], labelled)
        self.assertIn('<label class="check"><input type="checkbox" id="consent">', HTML)       # wrapped label
        self.assertIn("aria-describedby=\"files-rules\"", HTML)

    def test_the_tabs_are_wired_like_tabs(self):
        self.assertEqual(by_id("tab-papers")["aria-selected"], "true")
        self.assertEqual(by_id("tab-files")["aria-selected"], "false")
        self.assertEqual(by_id("tab-files")["tabindex"], "-1")
        self.assertEqual((by_id("tab-papers")["aria-controls"], by_id("tab-files")["aria-controls"]),
                         ("panel-papers", "panel-files"))
        self.assertEqual((by_id("panel-papers")["aria-labelledby"], by_id("panel-files")["aria-labelledby"]),
                         ("tab-papers", "tab-files"))
        self.assertEqual(by_id("tab-papers")["role"], "tab")
        self.assertEqual(by_id("panel-papers")["role"], "tabpanel")

    def test_what_is_hidden_until_it_is_needed(self):
        for identifier in ("tab-files", "panel-files", "files-ready"):
            self.assertIn("hidden", by_id(identifier), identifier)
        for identifier in ("tab-papers", "panel-papers", "files-setup"):
            self.assertNotIn("hidden", by_id(identifier), identifier)
        self.assertIn("disabled", by_id("upload-btn"))

    def test_the_status_and_answer_areas_are_announced_to_screen_readers(self):
        self.assertEqual(by_id("files-status")["role"], "status")
        for identifier in ("papers-out", "files-out"):
            self.assertEqual(by_id(identifier)["aria-live"], "polite")

    def test_the_fields_match_what_the_server_accepts(self):
        for identifier in ("papers-q", "files-q"):
            self.assertEqual(by_id(identifier)["maxlength"], str(MAX_QUESTION_CHARS))
            self.assertIn("required", by_id(identifier))
        accept = by_id("file-input")["accept"].split(",")
        self.assertEqual(sorted(accept), sorted(ALLOWED_TYPES))
        self.assertIn("multiple", by_id("file-input"))

    def test_the_submit_buttons_say_which_action_they_do(self):
        values = [attrs["value"] for tag, attrs in ELEMENTS if tag == "button" and attrs.get("type") == "submit" and "value" in attrs]
        self.assertEqual(values, ["ask", "search"])


class HtmlWordsTests(unittest.TestCase):
    def test_the_notice_tells_the_visitor_where_their_files_go_and_for_how_long(self):
        notice = " ".join(by_text("files-notice").split())
        for needed in ("Google Gemini", "memory only", "never saved to disk", f"{IDLE_SECONDS // 60} minutes without use",
                       f"{MAX_AGE_SECONDS // 60} minutes in all", "End session", "not allowed to share with Google"):
            self.assertIn(needed, notice)

    def test_the_papers_tab_says_which_button_sends_data_to_gemini(self):
        note = " ".join(by_text("papers-note").split())
        self.assertIn("Only find papers stays on this server", note)
        self.assertIn("Answer with sources sends your question and the best matching abstracts to Google Gemini", note)

    def test_the_stated_limits_match_the_real_ones(self):
        rules = " ".join(by_text("files-rules").split()).replace("\u00a0", " ")
        self.assertIn(f"Up to {MAX_FILES} files", rules)
        self.assertIn(f"{MAX_FILE_BYTES // (1024 * 1024)} MB each", rules)
        self.assertIn(f"{MAX_TOTAL_BYTES // (1024 * 1024)} MB in all", rules)
        for extension in ALLOWED_TYPES:
            self.assertIn(extension, rules)

    def test_the_examples_are_real_questions_not_dataset_claims(self):
        examples = [t.strip() for t in re.findall(r'<button type="button" class="example">(.*?)</button>', HTML)]
        self.assertGreaterEqual(len(examples), 3)
        for example in examples:
            self.assertTrue(example.endswith("?"), example)
            self.assertLessEqual(len(example), MAX_QUESTION_CHARS)

    def test_the_footer_credits_the_dataset_and_its_licence_and_is_honest_about_the_check(self):
        self.assertIn("SciFact (Wadden et al., 2020)", TEXT)
        self.assertIn("CC BY-NC 2.0", TEXT)
        self.assertIn("non-commercial", TEXT)
        self.assertIn("cannot tell whether a claim is true", TEXT)

    def test_there_is_a_visible_h1_and_a_skip_link(self):
        self.assertEqual([tag for tag, _ in ELEMENTS].count("h1"), 1)
        self.assertIn('<a class="skip" href="#main">', HTML)


def by_text(identifier):
    """The visible text inside the element with this id (the element's whole subtree)."""
    start = re.search(rf'<(\w+)[^>]*\bid="{identifier}"[^>]*>', HTML)
    tag = start.group(1)
    depth, position = 1, start.end()
    for match in re.finditer(rf"<(/?){tag}\b[^>]*>", HTML[position:]):
        depth += -1 if match.group(1) else 1
        if depth == 0:
            inner = HTML[position:position + match.start()]
            break
    inner = re.sub(r"<[^>]+>", " ", inner)
    return inner.replace("&rsquo;", "\u2019").replace("&nbsp;", "\u00a0")


class CssTests(unittest.TestCase):
    def test_nothing_is_loaded_from_elsewhere(self):
        for banned in ("@import", "url(", "http:", "https:", "@font-face", "expression("):
            self.assertNotIn(banned, CSS)

    def test_fonts_are_the_ones_on_the_visitors_computer(self):
        for line in re.findall(r"--(?:serif|typed):[^;]+;", CSS):
            self.assertTrue(line.rstrip(";").endswith(("serif", "monospace")), line)

    def test_important_is_used_only_to_make_hidden_really_hidden(self):
        self.assertEqual(re.findall(r"[^\n]*!important[^\n]*", CSS), ["[hidden] { display: none !important; }"])

    def test_every_class_used_in_the_html_is_styled(self):
        used = {c for _, attrs in ELEMENTS for c in attrs.get("class", "").split()}
        styled = set(re.findall(r"\.([A-Za-z][\w-]*)", CSS))
        self.assertEqual(sorted(used - styled), [])

    def test_the_classes_the_script_will_add_are_styled(self):
        styled = set(re.findall(r"\.([A-Za-z][\w-]*)", CSS))
        for name in ("slip", "slip-no", "slip-title", "slip-text", "slip-id", "slips", "results", "sources", "typed",
                     "answer-text", "stamp", "r0", "r1", "r2", "verdict", "ok", "warn", "flags", "problem", "empty",
                     "out-title", "sources-wrap", "hit", "working", "chosen", "name", "size"):
            if name in ("results", "ok"):
                continue                # these two only label the element; they need no style of their own
            self.assertIn(name, styled, name)

    def test_keyboard_focus_is_always_visible(self):
        self.assertIn(":focus-visible", CSS)
        for selector in (".btn:focus-visible", ".tab:focus-visible", ".example:focus-visible", ".stamp:focus-visible"):
            self.assertIn(selector, CSS)
        self.assertIn(".line:focus", CSS)
        self.assertNotRegex(CSS, r"outline:\s*(none|0)\b")

    def test_motion_is_switched_off_when_the_visitor_asks(self):
        block = CSS[CSS.index("prefers-reduced-motion"):]
        self.assertIn("animation: none", block)

    def test_there_is_a_phone_layout(self):
        self.assertIn("@media (max-width: 40rem)", CSS)
        self.assertIn("box-sizing: border-box", CSS)

    def test_text_is_readable_on_every_background_it_sits_on(self):
        c = colours()
        pairs = [("ink", "sheet", 7), ("ink", "slip", 7), ("ink-soft", "sheet", 4.5), ("ink-soft", "slip", 4.5),
                 ("stamp", "sheet", 4.5), ("stamp", "slip", 4.5), ("brick", "sheet", 4.5), ("brick", "slip", 4.5),
                 ("ink", "desk", 4.5), ("ink", "marker", 7), ("ink-soft", "marker", 4.5), ("stamp", "marker", 4.5)]
        for foreground, background, needed in pairs:
            self.assertGreaterEqual(contrast(c[foreground], c[background]), needed, (foreground, background))
        self.assertGreaterEqual(contrast("#ffffff", c["stamp"]), 4.5)
        self.assertGreaterEqual(contrast("#ffffff", c["stamp-deep"]), 4.5)
        self.assertGreaterEqual(contrast(c["ink"], "#a5b09f"), 4.5)           # the tab that is not selected
        placeholder = re.search(r"::placeholder \{ color: (#[0-9a-f]{6})", CSS).group(1)
        self.assertGreaterEqual(contrast(placeholder, c["sheet"]), 4.5)

    def test_the_palette_has_the_agreed_names(self):
        self.assertEqual(sorted(colours()), sorted(["desk", "sheet", "slip", "ink", "ink-soft", "rule", "stamp",
                                                    "stamp-deep", "brick", "marker"]))


if __name__ == "__main__":
    unittest.main()
import unittest

from ocr import Classifier, FONT, Recognizer, make_blank, render_glyph, render_text, trim


class OCRTests(unittest.TestCase):
    def setUp(self):
        self.ocr = Recognizer()

    def test_recognizes_all_digits(self):
        image = render_text("0123456789")
        self.assertEqual(self.ocr.recognize(image), "0123456789")

    def test_recognizes_spaced_digits(self):
        self.assertEqual(self.ocr.recognize(render_text("12 34")), "12 34")

    def test_blank_image_returns_empty_string(self):
        self.assertEqual(self.ocr.recognize(make_blank(30, 7)), "")
        self.assertEqual(self.ocr.recognize([]), "")

    def test_custom_template_and_trim(self):
        clf = Classifier(FONT)
        custom = [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
        clf.add_template("+", custom)
        self.assertEqual(clf.predict(custom), "+")
        self.assertEqual(len(trim(render_glyph("1"))), 10)

    def test_render_grid_shape(self):
        clean = [[1 if ch == "#" else 0 for ch in row] for row in FONT["0"]]
        self.assertEqual(render_glyph("0"), clean)
        self.assertEqual(len(render_text("01")[0]), 12)


if __name__ == "__main__":
    unittest.main()

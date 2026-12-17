import unittest

import vlm


class VLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = vlm.VLM()

    def test_patchify_count_and_shape(self):
        image = vlm.make_shape_image("circle", vlm.COLORS["red"], size=16)
        patches = vlm.patchify(image, 4)
        self.assertEqual(len(patches), 16)
        self.assertTrue(all(len(patch) == 4 * 4 * 3 for patch in patches))
        with self.assertRaises(ValueError):
            vlm.patchify(image, 5)

    def test_forward_logits_length_and_sensitivity(self):
        circle = vlm.make_shape_image("circle", vlm.COLORS["green"])
        square = vlm.make_shape_image("square", vlm.COLORS["green"])
        circle_logits = self.model.forward(circle)
        square_logits = self.model.forward(square)
        self.assertEqual(len(circle_logits), len(vlm.ANSWERS))
        self.assertTrue(all(isinstance(value, float) for value in circle_logits))
        self.assertNotEqual(circle_logits, square_logits)

    def test_answers_shape_questions(self):
        for shape in ("circle", "square"):
            image = vlm.make_shape_image(shape, vlm.COLORS["red"])
            self.assertEqual(self.model.answer("What shape is in the image?", image), shape)
            self.assertEqual(self.model.answer("Is it a circle?", image), shape)

    def test_answers_color_questions(self):
        for name, rgb in vlm.COLORS.items():
            image = vlm.make_shape_image("square", rgb)
            self.assertEqual(self.model.answer("What color is the object?", image), name)
            other = vlm.make_shape_image("circle", rgb)
            self.assertEqual(self.model.answer("Which colour is shown?", other), name)

    def test_question_type_handling(self):
        self.assertEqual(vlm.question_type("What shape is this?"), "shape")
        self.assertEqual(vlm.question_type("What color is the object?"), "color")
        self.assertEqual(vlm.question_type("Is it a square?"), "shape")
        self.assertEqual(vlm.question_type("Which colour do you see?"), "color")
        with self.assertRaises(ValueError):
            vlm.question_type("How many objects are there?")


if __name__ == "__main__":
    unittest.main()

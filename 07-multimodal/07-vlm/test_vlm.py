import unittest

import torch

import vlm


class VLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_data = vlm.synthetic_dataset(480, seed=0)
        cls.test_data = vlm.synthetic_dataset(128, seed=12345)
        cls.model = vlm.VLM(seed=0)
        cls.initial_weight = cls.model.encoder.patch_projection.weight.detach().clone()
        cls.model.fit(
            cls.train_data["images"],
            cls.train_data["shapes"],
            cls.train_data["colors"],
            steps=500,
            seed=0,
        )
        cls.history = list(cls.model.history)
        cls.metrics = vlm.evaluate(
            cls.model,
            cls.test_data["images"],
            cls.test_data["shapes"],
            cls.test_data["colors"],
        )

    def test_patchify_count_and_shape(self):
        image = vlm.make_shape_image("circle", vlm.COLORS["red"], size=16)
        patches = vlm.patchify(image, 4)
        self.assertEqual(tuple(patches.shape), (16, 48))
        self.assertGreaterEqual(patches.min().item(), 0.0)
        self.assertLessEqual(patches.max().item(), 1.0)
        with self.assertRaises(ValueError):
            vlm.patchify(image, 5)

    def test_forward_returns_answer_logits(self):
        image = vlm.image_to_batch(vlm.make_shape_image("square", vlm.COLORS["blue"]))
        shape_logits = self.model(image, ["What shape is this?"])
        color_logits = self.model(image, ["What color is the object?"])
        self.assertEqual(tuple(shape_logits.shape), (1, len(vlm.ANSWERS)))
        self.assertTrue(torch.isfinite(shape_logits).all())
        self.assertFalse(torch.allclose(shape_logits, color_logits))

    def test_training_updates_weights_and_reduces_loss(self):
        self.assertEqual(len(self.history), 500)
        self.assertFalse(torch.allclose(self.initial_weight, self.model.encoder.patch_projection.weight))
        first = sum(self.history[:20]) / 20
        last = sum(self.history[-20:]) / 20
        self.assertLess(last, first * 0.5)

    def test_heldout_shape_accuracy(self):
        self.assertGreater(self.metrics["shape"], 0.90)

    def test_heldout_color_accuracy(self):
        self.assertGreater(self.metrics["color"], 0.90)

    def test_single_image_answers_with_jittered_grid(self):
        for shape in vlm.SHAPES:
            for color_name in vlm.COLOR_ANSWERS:
                image = vlm.make_shape_image(
                    shape,
                    color_name,
                    offset=(1.0, -0.5),
                    scale=0.95,
                    noise=0.03,
                    seed=5,
                )
                self.assertEqual(self.model.answer("What shape is this?", image), shape)
                self.assertEqual(self.model.answer("Which colour is the object?", image), color_name)

    def test_question_type_handling(self):
        self.assertEqual(vlm.question_type("What shape is this?"), "shape")
        self.assertEqual(vlm.question_type("Is it a circle or a square?"), "shape")
        self.assertEqual(vlm.question_type("What color is the object?"), "color")
        self.assertEqual(vlm.question_type("Which colour do you see?"), "color")
        with self.assertRaises(ValueError):
            vlm.question_type("How many objects are there?")


if __name__ == "__main__":
    unittest.main()

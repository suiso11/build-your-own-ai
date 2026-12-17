import os
import tempfile
import unittest

import image_gen


class ImageGenTests(unittest.TestCase):
    def test_ppm_header_and_dimensions(self):
        image = image_gen.generate("sky sun", 32, 24)
        data = image.ppm_bytes()
        header = b"P6\n32 24\n255\n"
        self.assertTrue(data.startswith(header))
        self.assertEqual(len(data), len(header) + 32 * 24 * 3)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "out.ppm")
            image.save_ppm(path)
            with open(path, "rb") as file:
                self.assertEqual(file.read(), data)

    def test_same_prompt_is_deterministic(self):
        first = image_gen.generate("circle tree", 32, 24)
        second = image_gen.generate("circle tree", 32, 24)
        self.assertEqual(first.pixels, second.pixels)
        self.assertEqual(first.dominant_color(), second.dominant_color())

    def test_different_prompt_changes_pixels(self):
        self.assertNotEqual(
            image_gen.generate("meadow", 32, 24).pixels,
            image_gen.generate("harbor", 32, 24).pixels,
        )

    def test_keywords_change_dominant_colors(self):
        circle = image_gen.generate("circle", 32, 24)
        tree = image_gen.generate("tree", 32, 24)
        self.assertEqual(circle.dominant_color(), image_gen.PALETTE["circle"])
        self.assertEqual(tree.dominant_color(), image_gen.PALETTE["tree"])
        self.assertNotEqual(circle.dominant_color(), tree.dominant_color())

    def test_sky_and_sun_keywords(self):
        sky = image_gen.generate("sky sun", 32, 24)
        dark = image_gen.generate("night", 32, 24)

        def average_blue(image):
            total = sum(image.get(x, y)[2] for y in range(image.height) for x in range(image.width))
            return total / (image.width * image.height)

        self.assertGreater(average_blue(sky), average_blue(dark))
        sun = image_gen.PALETTE["sun"]
        yellow = sum(1 for y in range(sky.height) for x in range(sky.width) if sky.get(x, y) == sun)
        self.assertGreater(yellow, 10)

    def test_scene_spec_is_seeded_and_keyword_driven(self):
        scene = image_gen.plan_scene("Sun and CIRCLE", 32, 24)
        again = image_gen.plan_scene("sun and circle", 32, 24)
        self.assertEqual(scene["keywords"], ["sun", "circle"])
        self.assertEqual(scene["seed"], image_gen.prompt_seed("sun and circle"))
        self.assertEqual(scene["shapes"], again["shapes"])

    def test_drawing_clips_at_canvas_edges(self):
        image = image_gen.Image(8, 8)
        image.draw_circle(0, 0, 5, (255, 0, 0))
        image.draw_rect(-3, -3, 5, 5, (0, 255, 0))
        image.draw_line(-4, 8, 12, -2, (0, 0, 255))
        self.assertEqual(image.get(0, 0), (0, 255, 0))
        self.assertEqual(len(image.pixels), 8 * 8 * 3)


if __name__ == "__main__":
    unittest.main()

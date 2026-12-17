import unittest

import video_caption as vc

RED = (220, 60, 60)
BLUE = (60, 120, 230)
GREEN = (60, 180, 90)


class VideoCaptionTests(unittest.TestCase):
    def test_detects_separate_objects_and_shapes(self):
        frame = vc.make_frame(24, 16, [("circle", 6, 8, 3, RED), ("rect", 15, 4, 4, 4, BLUE)])
        detections = vc.detect_objects(frame)
        self.assertEqual(len(detections), 2)
        self.assertEqual({det.label for det in detections}, {"circle", "rect"})
        self.assertEqual({det.color for det in detections}, {RED, BLUE})

    def test_moving_object_yields_right_and_left_captions(self):
        right_frames = [vc.make_frame(24, 16, [("circle", 6 + i * 3, 8, 3, RED)]) for i in range(3)]
        right = vc.caption_video(right_frames)
        self.assertTrue(any("moves right" in caption for caption in right.captions))
        self.assertFalse(any("moves left" in caption for caption in right.captions))

        left_frames = [vc.make_frame(24, 16, [("circle", 18 - i * 3, 8, 3, RED)]) for i in range(3)]
        left = vc.caption_video(left_frames)
        self.assertTrue(any("moves left" in caption for caption in left.captions))
        self.assertFalse(any("moves right" in caption for caption in left.captions))

    def test_appearing_and_disappearing_objects(self):
        frames = [
            vc.make_frame(24, 16, []),
            vc.make_frame(24, 16, [("rect", 4, 4, 4, 4, BLUE)]),
            vc.make_frame(24, 16, [("rect", 4, 4, 4, 4, BLUE)]),
            vc.make_frame(24, 16, []),
        ]
        result = vc.caption_video(frames)
        self.assertTrue(any("blue rect appears" in c and c.startswith("frame 1:") for c in result.captions))
        self.assertTrue(any("blue rect exits" in c and c.startswith("frame 3:") for c in result.captions))
        self.assertEqual(len(result.tracks), 1)
        self.assertEqual(result.tracks[0].frames, [1, 2])

    def test_static_objects_are_counted(self):
        frames = [
            vc.make_frame(24, 16, [("circle", 12, 8, 3, RED), ("circle", 4, 12, 2, GREEN)])
            for _ in range(3)
        ]
        result = vc.caption_video(frames)
        self.assertEqual(len(result.tracks), 2)
        self.assertEqual([track.frames for track in result.tracks], [[0, 1, 2], [0, 1, 2]])
        visible = [c for c in result.captions if "visible" in c]
        self.assertTrue(visible)
        self.assertTrue(all("2 objects visible" in c for c in visible))
        self.assertTrue(any("1 red circle" in c for c in visible))
        self.assertTrue(any("stays still" in c for c in result.captions))

    def test_deterministic_captions_and_timer(self):
        frames = [vc.make_frame(24, 16, [("circle", 6 + 3 * i, 8, 3, RED)]) for i in range(3)]
        first = vc.caption_video(frames)
        second = vc.caption_video(frames)
        self.assertEqual(first.captions, second.captions)
        self.assertEqual(len(first.tracks), len(second.tracks))
        self.assertGreaterEqual(first.elapsed, 0.0)
        self.assertLess(first.elapsed, 5.0)

    def test_empty_video_and_empty_frame(self):
        empty = vc.caption_video([])
        self.assertEqual(empty.captions, [])
        self.assertEqual(empty.tracks, [])
        blank = vc.caption_video([vc.make_frame(12, 8, [])])
        self.assertEqual(blank.captions, ["frame 0: 0 objects visible"])
        self.assertEqual(blank.tracks, [])


if __name__ == "__main__":
    unittest.main()

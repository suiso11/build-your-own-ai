import unittest

from distill import (
    LinearStudent,
    entropy,
    kl_divergence,
    softmax,
    train_student,
)


def teacher_logits(x):
    return [2.0 * x[0] - x[1], -x[0] + 2.0 * x[1]]


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


class TestDistill(unittest.TestCase):
    def test_temperature_changes_softness(self):
        logits = [2.0, 0.5, -1.0]
        sharp = softmax(logits, temperature=0.5)
        mid = softmax(logits, temperature=1.0)
        flat = softmax(logits, temperature=5.0)
        for probs in (sharp, mid, flat):
            self.assertAlmostEqual(sum(probs), 1.0, places=10)
            self.assertEqual(argmax(probs), 0)
        self.assertGreater(max(sharp), max(mid))
        self.assertGreater(max(mid), max(flat))
        self.assertLess(entropy(sharp), entropy(mid))
        self.assertLess(entropy(mid), entropy(flat))
        self.assertLess(kl_divergence(mid, mid), 1e-12)
        self.assertGreater(kl_divergence(mid, flat), 0.0)

    def test_student_matches_teacher_and_kl_decreases(self):
        data = [
            [1.0, 0.0],
            [0.8, 0.2],
            [0.0, 1.0],
            [0.2, 0.8],
            [-1.0, 0.0],
            [-0.8, -0.2],
            [0.0, -1.0],
            [-0.2, -0.8],
        ]
        student = LinearStudent(2, 2, seed=0)
        history = train_student(
            teacher_logits, student, data, T=2.0, epochs=150, lr=2.0
        )
        self.assertEqual(len(history), 151)
        self.assertGreater(history[0], 0.0)
        self.assertLess(history[-1], history[0])
        for x in data:
            self.assertEqual(
                argmax(student.logits(x)),
                argmax(teacher_logits(x)),
            )

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            softmax([1.0, 2.0], temperature=0.0)
        student = LinearStudent(2, 2, seed=1)
        with self.assertRaises(ValueError):
            train_student(teacher_logits, student, [], epochs=1)


if __name__ == "__main__":
    unittest.main()

import unittest

from duetq import _kmeans_1d, quantize_linear


class DuetQTests(unittest.TestCase):
    def test_one_dimensional_kmeans_finds_global_partition(self):
        centers, assignments = _kmeans_1d([0.0, 1.0, 9.0, 10.0], 2)
        self.assertEqual(centers, [0.5, 9.5])
        self.assertEqual(assignments, [0, 0, 1, 1])

    def test_exactly_representable_weight_matrix_has_zero_reconstruction_loss(self):
        x = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        w = [[0.0, 10.0], [1.0, 10.0]]
        result = quantize_linear(x, w, levels=2, max_iterations=40)
        self.assertAlmostEqual(result.reconstruction_loss, 0.0, places=10)
        self.assertEqual(result.quantized, w)

    def test_two_level_limit_is_respected_per_output_channel(self):
        x = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        w = [[-2.0, 1.0], [0.0, 1.0], [3.0, 1.0]]
        result = quantize_linear(x, w, levels=2, max_iterations=40)
        self.assertLessEqual(len(set(row[0] for row in result.quantized)), 2)
        self.assertEqual(len(set(row[1] for row in result.quantized)), 1)
        self.assertGreater(result.reconstruction_loss, 0.0)

    def test_invalid_shapes_and_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            quantize_linear([[1.0, 2.0]], [[1.0]], levels=2)
        with self.assertRaises(ValueError):
            quantize_linear([[1.0]], [[1.0]], levels=0)


if __name__ == "__main__":
    unittest.main()

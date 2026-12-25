import unittest

from duetq import _kmeans_1d, quantize_linear


class DuetQTests(unittest.TestCase):
    def test_one_dimensional_kmeans_finds_global_partition(self):
        centers, assignments = _kmeans_1d([0.0, 1.0, 9.0, 10.0], 2)
        self.assertEqual(centers, [0.5, 9.5])
        self.assertEqual(assignments, [0, 0, 1, 1])

    def test_identity_hessian_quantization_matches_exact_levels(self):
        weights = [[0.0, 10.0], [1.0, 10.0]]
        result = quantize_linear([[1.0, 0.0], [0.0, 1.0]], weights, levels=2, max_iterations=40)
        self.assertAlmostEqual(result.reconstruction_loss, 0.0, places=10)
        self.assertEqual(result.quantized, weights)

    def test_nonuniform_projection_reduces_reconstruction_error(self):
        x = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        w = [[-2.0, 1.0], [0.0, 1.0], [3.0, 1.0]]
        result = quantize_linear(x, w, levels=2, max_iterations=40)
        self.assertLessEqual(len(set(row[0] for row in result.quantized)), 2)
        self.assertEqual(len(set(row[1] for row in result.quantized)), 1)
        self.assertLess(result.reconstruction_loss, 3.0)

    def test_weighted_hessian_matches_explicitly_scaled_calibration_rows(self):
        x = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        w = [[-2.0, 4.0], [0.2, 4.0]]
        weights = [2.0, 0.5, 1.5]
        lhs = quantize_linear(x, w, levels=1, sample_weights=weights, max_iterations=40)
        scaled_x = [[row[j] * weights[i] ** 0.5 for j in range(2)] for i, row in enumerate(x)]
        rhs = quantize_linear(scaled_x, w, levels=1, max_iterations=40)
        self.assertAlmostEqual(lhs.reconstruction_loss, rhs.reconstruction_loss, places=9)

    def test_invalid_shapes_and_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            quantize_linear([[1.0, 2.0]], [[1.0]], levels=2)
        with self.assertRaises(ValueError):
            quantize_linear([[1.0]], [[1.0]], levels=0)
        with self.assertRaises(ValueError):
            quantize_linear([[1.0]], [[1.0]], levels=1, sample_weights=[0.0])


if __name__ == "__main__":
    unittest.main()

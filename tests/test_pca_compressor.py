import numpy as np
import pytest
from lib.pca_compressor import (
    PCACompressor, ImageCompressor,
    mean_squared_error, psnr, generate_test_image,
)


# ── Helper fixtures ───────────────────────────────────────────────────────

@pytest.fixture
def simple_data():
    """Simple 2D data with clear principal direction."""
    rng = np.random.default_rng(42)
    x = rng.normal(0, 3, 50)
    y = 2 * x + rng.normal(0, 0.5, 50)
    return np.column_stack([x, y])


@pytest.fixture
def test_image():
    return generate_test_image(20, 30, rank=5, seed=42)


# ── PCACompressor Init ────────────────────────────────────────────────────

class TestPCAInit:
    def test_stores_n_components(self):
        pca = PCACompressor(n_components=3)
        assert pca.n_components == 3

    def test_rejects_n_components_less_than_1(self):
        with pytest.raises(ValueError):
            PCACompressor(n_components=0)


# ── PCACompressor Fit ─────────────────────────────────────────────────────

class TestPCAFit:
    def test_computes_mean(self, simple_data):
        pca = PCACompressor(n_components=1)
        pca.fit(simple_data)
        expected_mean = simple_data.mean(axis=0)
        np.testing.assert_allclose(pca.mean_, expected_mean, atol=1e-10)

    def test_components_shape(self, simple_data):
        pca = PCACompressor(n_components=1)
        pca.fit(simple_data)
        assert pca.components_.shape == (1, 2)

    def test_components_are_orthonormal(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, (100, 5))
        pca = PCACompressor(n_components=3)
        pca.fit(data)
        # Check orthonormality: C @ C^T should be identity
        product = pca.components_ @ pca.components_.T
        np.testing.assert_allclose(product, np.eye(3), atol=1e-10)

    def test_fit_returns_self(self, simple_data):
        pca = PCACompressor(n_components=1)
        result = pca.fit(simple_data)
        assert result is pca


# ── PCACompressor Transform ──────────────────────────────────────────────

class TestPCATransform:
    def test_output_shape(self, simple_data):
        pca = PCACompressor(n_components=1)
        pca.fit(simple_data)
        projected = pca.transform(simple_data)
        assert projected.shape == (50, 1)

    def test_projects_onto_components(self, simple_data):
        pca = PCACompressor(n_components=2)
        pca.fit(simple_data)
        projected = pca.transform(simple_data)
        assert projected.shape == (50, 2)

    def test_centered_data(self, simple_data):
        pca = PCACompressor(n_components=2)
        pca.fit(simple_data)
        projected = pca.transform(simple_data)
        # Mean of projected data should be near zero
        assert abs(projected.mean()) < 1e-10


# ── PCACompressor Inverse Transform ──────────────────────────────────────

class TestPCAInverse:
    def test_full_components_recover_original(self, simple_data):
        pca = PCACompressor(n_components=2)
        pca.fit(simple_data)
        projected = pca.transform(simple_data)
        reconstructed = pca.inverse_transform(projected)
        np.testing.assert_allclose(reconstructed, simple_data, atol=1e-10)

    def test_partial_components_lose_info(self, simple_data):
        pca = PCACompressor(n_components=1)
        pca.fit(simple_data)
        projected = pca.transform(simple_data)
        reconstructed = pca.inverse_transform(projected)
        mse = mean_squared_error(simple_data, reconstructed)
        assert mse > 0

    def test_output_shape(self, simple_data):
        pca = PCACompressor(n_components=1)
        pca.fit(simple_data)
        projected = pca.transform(simple_data)
        reconstructed = pca.inverse_transform(projected)
        assert reconstructed.shape == simple_data.shape


# ── Explained Variance ───────────────────────────────────────────────────

class TestExplainedVariance:
    def test_sums_to_at_most_1(self, simple_data):
        pca = PCACompressor(n_components=2)
        pca.fit(simple_data)
        ratios = pca.explained_variance_ratio()
        assert abs(ratios.sum() - 1.0) < 1e-10

    def test_sorted_descending(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, (100, 5))
        pca = PCACompressor(n_components=5)
        pca.fit(data)
        ratios = pca.explained_variance_ratio()
        for i in range(len(ratios) - 1):
            assert ratios[i] >= ratios[i + 1]

    def test_first_component_dominates_correlated_data(self, simple_data):
        pca = PCACompressor(n_components=2)
        pca.fit(simple_data)
        ratios = pca.explained_variance_ratio()
        assert ratios[0] > 0.9  # first component should capture most variance

    def test_total_explained_variance(self, simple_data):
        pca = PCACompressor(n_components=1)
        pca.fit(simple_data)
        total = pca.total_explained_variance()
        assert 0 < total <= 1.0


# ── ImageCompressor ──────────────────────────────────────────────────────

class TestImageCompressor:
    def test_compress_returns_smaller_data(self, test_image):
        ic = ImageCompressor(n_components=3)
        compressed = ic.compress(test_image)
        assert compressed.shape[1] < test_image.shape[1]

    def test_decompress_returns_correct_shape(self, test_image):
        ic = ImageCompressor(n_components=3)
        compressed = ic.compress(test_image)
        restored = ic.decompress(compressed)
        assert restored.shape == test_image.shape

    def test_decompress_clips_to_valid_range(self, test_image):
        ic = ImageCompressor(n_components=3)
        compressed = ic.compress(test_image)
        restored = ic.decompress(compressed)
        assert restored.min() >= 0
        assert restored.max() <= 255

    def test_compression_ratio_greater_than_1(self, test_image):
        ic = ImageCompressor(n_components=3)
        ic.compress(test_image)
        ratio = ic.compression_ratio(test_image.shape)
        assert ratio > 1.0

    def test_reconstruct_image_convenience(self, test_image):
        ic = ImageCompressor(n_components=5)
        restored = ic.reconstruct_image(test_image)
        assert restored.shape == test_image.shape


# ── Quality Metrics ──────────────────────────────────────────────────────

class TestMetrics:
    def test_mse_identical(self):
        a = np.array([1.0, 2.0, 3.0])
        assert mean_squared_error(a, a) == 0.0

    def test_mse_different(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([2.0, 3.0, 4.0])
        assert mean_squared_error(a, b) == 1.0

    def test_psnr_finite(self):
        a = np.array([100.0, 200.0])
        b = np.array([110.0, 190.0])
        result = psnr(a, b)
        assert np.isfinite(result)
        assert result > 0


# ── Generate Test Image ──────────────────────────────────────────────────

class TestGenerateImage:
    def test_correct_shape(self):
        img = generate_test_image(10, 15, rank=3)
        assert img.shape == (10, 15)

    def test_deterministic_with_seed(self):
        img1 = generate_test_image(10, 15, rank=3, seed=42)
        img2 = generate_test_image(10, 15, rank=3, seed=42)
        np.testing.assert_array_equal(img1, img2)


# ── Integration ──────────────────────────────────────────────────────────

class TestIntegration:
    def test_more_components_lower_mse(self, test_image):
        ic_few = ImageCompressor(n_components=2)
        ic_many = ImageCompressor(n_components=10)
        restored_few = ic_few.reconstruct_image(test_image)
        restored_many = ic_many.reconstruct_image(test_image)
        mse_few = mean_squared_error(test_image, restored_few)
        mse_many = mean_squared_error(test_image, restored_many)
        assert mse_many < mse_few

    def test_full_rank_perfect_reconstruction(self):
        img = generate_test_image(10, 15, rank=5, seed=42)
        ic = ImageCompressor(n_components=10)  # more than rank
        restored = ic.reconstruct_image(img)
        mse = mean_squared_error(img, restored)
        assert mse < 1.0  # near-perfect


# ── Edge Cases ───────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_single_component(self, simple_data):
        pca = PCACompressor(n_components=1)
        projected = pca.fit_transform(simple_data)
        assert projected.shape == (50, 1)

    def test_n_components_equals_n_features(self, simple_data):
        pca = PCACompressor(n_components=2)
        pca.fit(simple_data)
        projected = pca.transform(simple_data)
        reconstructed = pca.inverse_transform(projected)
        np.testing.assert_allclose(reconstructed, simple_data, atol=1e-10)

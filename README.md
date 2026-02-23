# PCA Image Compressor

A ZeroCourse project for Q13: Mathematics for Machine Learning (Week 2).

## What You'll Build

Implement PCA (Principal Component Analysis) from scratch using NumPy. Apply it to image compression by keeping only the top-k principal components.

### Classes and Functions

| Component | Description |
|-----------|-------------|
| `PCACompressor(n_components)` | PCA for dimensionality reduction |
| `PCACompressor.fit(data)` | Compute mean, covariance, eigenvectors |
| `PCACompressor.transform(data)` | Project data onto principal components |
| `PCACompressor.inverse_transform(projected)` | Reconstruct data from projection |
| `PCACompressor.fit_transform(data)` | Fit then transform (convenience) |
| `PCACompressor.explained_variance_ratio()` | Fraction of variance per component |
| `PCACompressor.total_explained_variance()` | Total variance explained by kept components |
| `ImageCompressor(n_components)` | Apply PCA to compress/decompress images |
| `ImageCompressor.compress(image_data)` | Compress image using PCA |
| `ImageCompressor.decompress(compressed_data)` | Decompress image, clip to [0, 255] |
| `ImageCompressor.compression_ratio(original_shape)` | Compute compression ratio |
| `ImageCompressor.reconstruct_image(image_data)` | Compress then decompress (convenience) |
| `mean_squared_error(original, reconstructed)` | Compute MSE between two arrays |
| `psnr(original, reconstructed, max_val)` | Peak Signal-to-Noise Ratio in dB |
| `generate_test_image(rows, cols, rank, seed)` | Generate low-rank test image |

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the tests (they will all fail initially):
   ```bash
   python -m pytest tests/ --tb=short
   ```

3. Open `lib/pca_compressor.py` and implement each function/class.

4. Run the tests again to check your progress.

## Suggested Implementation Order

1. **`mean_squared_error`** and **`psnr`** — simple math helpers
2. **`generate_test_image`** — creates test data
3. **`PCACompressor.__init__`** — store n_components, validate
4. **`PCACompressor.fit`** — center data, compute covariance, eigendecompose
5. **`PCACompressor.transform`** — project onto components
6. **`PCACompressor.inverse_transform`** — reconstruct from projection
7. **`PCACompressor.fit_transform`** — combines fit + transform
8. **Explained variance methods** — ratios from eigenvalues
9. **`ImageCompressor`** — wraps PCACompressor for image data

## Tips

- Use `np.linalg.eigh` for eigendecomposition (returns sorted ascending — reverse them).
- The covariance matrix is `(X_centered.T @ X_centered) / (n - 1)`.
- Components are the top-k eigenvectors stored as rows: shape `(n_components, n_features)`.
- `transform`: `projected = (data - mean) @ components.T`
- `inverse_transform`: `reconstructed = projected @ components + mean`
- For `generate_test_image`, multiply two random matrices `A(rows, rank) @ B(rank, cols)` and clip to [0, 255].

## Running Tests

```bash
python -m pytest tests/                            # Run all tests
python -m pytest tests/ -v                         # Verbose output
python -m pytest tests/ -k "TestPCAFit"            # Run only PCA fit tests
python -m pytest tests/ -k "TestImageCompressor"   # Run only image tests
```

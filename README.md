# DuetQ: tiny-matrix quantization reference

**TL;DR:** A standard-library-only, small-matrix reference for the core DuetQ idea: optimize reconstruction weights and per-output-channel scalar codebooks together using an ADMM split, with globally optimal one-dimensional squared-error K-means projections. Four synthetic unit tests pass.

Paper: [DuetQ: Jointly Optimizing Codebooks and Assignments for Low-Bit Post-Training Quantization](https://arxiv.org/abs/2612.41241), Zhexuan Gu, Zonglin Yang, Guan Wang, and Yancheng Yuan (2026-12-24).

## Method in brief

For calibration inputs `X` and full-precision layer weights `W`, seek a quantized matrix `Q` minimizing `0.5 * ||XQ - XW||_F^2`, with at most `K=2^bits` scalar values per output channel. The reference uses the paper's auxiliary-variable ADMM form: continuous reconstruction update solves `(XᵀX + σI) Ŵ = XᵀXW + σ(Y - Z/σ)`, then an exact 1-D K-means projection updates channel codebooks/assignments, and the scaled dual variable is updated. Final projection returns the codebook-constrained weights.

## Run

Python 3.10+; no external dependencies.

```bash
python3 -m unittest discover -s tests -v
```

Four tests check global 1-D clustering on a known case, zero loss for exactly representable weights, the per-column codebook-size constraint, and invalid inputs.

## Example

```python
from duetq import quantize_linear

result = quantize_linear(
    inputs=[[1, 0], [0, 1], [1, 1]],
    weights=[[0, 10], [1, 10]],
    levels=2,
)
print(result.quantized, result.reconstruction_loss)
```

`levels=2` means at most two reconstruction values per output channel. `DuetQResult` includes the quantized matrix, per-column codebooks, iteration count, reconstruction loss, and convergence flag.

## Limitations and differences from the paper

- This is a tiny educational CPU solver; `_kmeans_1d` uses O(K·n²) dynamic programming, and continuous updates use pure-Python Gauss-Jordan elimination. It is not suitable for transformer layers.
- Supports only unweighted layer-wise reconstruction and nonuniform per-output scalar codebooks. It does not implement affine/equal-spacing branch-and-bound, group quantization, loss-aware Fisher weighting, calibration data collection, model integration, or diffusion-transformer evaluation.
- Uses fixed ADMM penalty, a simple primal-residual stop criterion, and a final projection. These choices are not a faithful reproduction of the paper's full convergence/KKT stopping and refinement protocol.
- No model, dataset, perplexity, zero-shot task, or image-generation result was run. All results in this repo are synthetic unit tests; paper metrics remain author-reported and unverified here.
- The authors report releasing quantized Mistral-7B and PixArt-Σ checkpoints on Hugging Face. No official code repository was located during this implementation check.

## Citation

```bibtex
@article{gu2026duetq,
  title   = {DuetQ: Jointly Optimizing Codebooks and Assignments for Low-Bit Post-Training Quantization},
  author  = {Gu, Zhexuan and Yang, Zonglin and Wang, Guan and Yuan, Yancheng},
  journal = {arXiv preprint arXiv:2612.41241},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.41241}
}
```

## License

MIT; see `LICENSE`.

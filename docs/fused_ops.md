# Fused Operations in ONNX Runtime Backend (`compute-onnx`)

This document describes the implementation, mapping, and limitations of fused operations (`compute.FusedOps`) in `github.com/gomlx/compute-onnx`, as well as potential ONNX fused operations for future backend additions.

---

## 1. Overview of `compute.Backend` Fused Ops Mapping

GoMLX defines a set of high-level optional fused operations in `compute.FusedOps` (`github.com/gomlx/compute/fused_ops.go`). Backends indicate their support for these operations in `Capabilities().Operations`. If supported, GoMLX emits the backend's fused operation directly; if unsupported, GoMLX automatically decomposes the fused operation into standard primitive graph nodes.

Below is the summary mapping of `compute.Backend` fused operations to ONNX operators:

| `compute.Backend` Fused Op | ONNX Operator / Graph Mapping | Support Status in `compute-onnx` |
| :--- | :--- | :--- |
| `FusedSoftmax` | Standard ONNX `Softmax` (opset 13+) | **Supported** |
| `FusedActivation` | Standard ONNX operators (`Relu`, `Sigmoid`, `HardSigmoid`, `LeakyRelu`, `Selu`, `Silu`, `HardSwish`, `Tanh`, `Gelu`, `SwiGLU`) | **Supported** |
| `FusedActivationVJP` | Backward gradient graph | **Not Implemented** (Falls back to decomposed VJP) |
| `FusedLayerNorm` | Standard ONNX `LayerNormalization` (opset 17+) | **Supported** (with trailing contiguous axes restriction) |
| `FusedDense` | ONNX `MatMul` / `Einsum` + `Add` + `FusedActivation` | **Supported** (Supports all activations except `ActivationSwiGLU`) |
| `FusedDenseVJP` | Backward gradient graph | **Not Implemented** (Falls back to decomposed VJP) |
| `FusedScaledDotProductAttention` | ONNX Graph / `Softmax( (Q @ K^T) * scale + mask + bias ) @ V` (Fused by ORT Session Optimizer) | **Supported** (Forward Pass with Causal, Masks, Biases, GQA, SeqLen) |
| `FusedScaledDotProductAttentionVJP` | Direct backward gradient graph | **Not Implemented** (Falls back to decomposed VJP) |
| `FusedAttentionQKVProjection` | ONNX `MatMul` + `Slice` (Q, K, V) + `Add` (bias) | **Supported** (for 2D, 3D, 4D input ranks) |
| `FusedQuantizedDense` | Dequantization (`ConvertDType`, `Sub`, `Mul`) + `FusedDense` | **Supported** (for `QuantLinear`) |
| `FusedTopK` | Standard ONNX `TopK` (opset 11+) + `Cast` (`Int64` -> `Int32`) | **Supported** |
| `QuantizedGather` | Row gather with on-the-fly block dequantization / sub-byte unpacking | **Not Implemented** (delegates to GoMLX decomposed fallback) |

---

## 2. Detailed Operator Mapping & Conversion Limitations

### 2.1 `FusedSoftmax`
- **GoMLX Interface**: `FusedSoftmax(x Value, axis int) (Value, error)`
- **ONNX Operator**: Standard ONNX `Softmax` (opset 13+)
- **Attributes**: `axis` (int64)
- **Shortcomings & Limitations**:
  - `axis` must be non-negative (`0 <= axis < rank`). Negative axis indices must be normalized by the caller before invoking `FusedSoftmax`.

---

### 2.2 `FusedActivation`
- **GoMLX Interface**: `FusedActivation(x Value, cfg ActivationConfig) (Value, error)`
- **ONNX Operator Mapping**:
  - `ActivationNone`: ONNX `Identity`
  - `ActivationRelu`: Standard ONNX `Relu`
  - `ActivationSigmoid`: Standard ONNX `Sigmoid`
  - `ActivationHardSigmoid`: Standard ONNX `HardSigmoid` (`alpha=0.2`, `beta=0.5`)
  - `ActivationLeakyRelu`: Standard ONNX `LeakyRelu` (`alpha=0.3`)
  - `ActivationSelu`: Standard ONNX `Selu` (`alpha=1.6732632`, `gamma=1.050701`)
  - `ActivationSilu`: Composed ONNX graph: `x * Sigmoid(x)`
  - `ActivationHardSwish`: Standard ONNX `HardSwish`
  - `ActivationTanh`: Standard ONNX `Tanh`
  - `ActivationGelu`: Standard ONNX `Gelu` (opset 20+) with `approximate="none"`
  - `ActivationGeluApproximate`: Standard ONNX `Gelu` (opset 20+) with `approximate="tanh"`
  - `ActivationSwiGLU`: ONNX `Slice` to split the last dimension into gate and value components, followed by `Silu(gate) * value`.
- **Shortcomings & Limitations**:
  - `ActivationSwiGLU` requires a static, even last dimension size and rank $\ge 1$.
  - `FusedActivationVJP` is not implemented (returns `ErrNotImplemented`), so GoMLX automatically decomposes the activation when calculating gradients during training.

---

### 2.3 `FusedLayerNorm`
- **GoMLX Interface**: `FusedLayerNorm(x Value, axes []int, epsilon float64, gamma, beta Value) (Value, error)`
- **ONNX Operator**: Standard ONNX `LayerNormalization` (opset 17+)
- **Attributes**: `axis` (int64), `epsilon` (float32)
- **Inputs**: `X`, `Scale` (gamma), optional `Bias` (beta). If `gamma` is `nil`, a constant tensor of 1s matching the normalized shape is generated.
- **Shortcomings & Limitations**:
  - **Trailing Contiguous Axes Restriction**: ONNX `LayerNormalization` standard operator normalizes across all axes starting from `axis` through `rank - 1`. Therefore, GoMLX `axes` MUST form a contiguous trailing suffix `[rank-k, ..., rank-1]`.
  - If `axes` does not form a contiguous trailing suffix (e.g., non-contiguous axes like `[0, 2]` for a 3D tensor or non-suffix axes), `FusedLayerNorm` returns `compute.ErrNotImplemented`, triggering GoMLX's decomposed fallback path.

---

### 2.4 `FusedDense`
- **GoMLX Interface**: `FusedDense(x, weight, bias Value, options DenseConfig) (Value, error)`
- **ONNX Operator Mapping**: Expressed via ONNX `DotGeneral` (`MatMul`/`Einsum`), optional ONNX `Add` for bias, and `FusedActivation(outVal, options.Activation)`.
- **ONNX Runtime Fusion**: ONNX Runtime's internal session graph optimizer (`GemmFusion`, `MatMulAddFusion`, `ActivationFusion`) automatically merges these sequential ONNX nodes into optimized fused execution kernels at runtime.
- **Supported Activations**: All activations from `ActivationConfig` except `ActivationSwiGLU` (which changes output dimensions and must be applied separately via `FusedActivation`).
- **Supported Weight Layouts**: `DenseLayoutInputOutputs` (`[in_features, out_features...]`) and `DenseLayoutOutputsInput` (`[out_features..., in_features]`).
- **VJP Support**: `FusedDenseVJP` returns `ErrNotImplemented`; GoMLX automatically differentiates via decomposition.

---

### 2.5 `FusedScaledDotProductAttention`
- **GoMLX Interface**:
  ```go
  FusedScaledDotProductAttention(
      query, key, value Value,
      axesLayout AttentionAxesLayout,
      options *ScaledDotProductAttentionConfig) (output Value, statesForVJP []Value, err error)
  ```
- **ONNX Operator Mapping**: Expressed as an optimized computational sub-graph: `Softmax( (query @ key^T) * scale + mask + bias ) @ value`.
- **Relationship to ONNX's `com.microsoft.MultiHeadAttention` and `com.microsoft.PackedAttention`**:
  - **Why not target `com.microsoft.MultiHeadAttention` or `com.microsoft.PackedAttention` directly for general SDPA?**
    1. **Input Expectations**: `com.microsoft.PackedAttention` expects a single 3D tensor of shape `[batch_size, sequence_length, query_hidden + 2 * kv_hidden]` combining packed Q, K, and V projections before head splitting. `com.microsoft.MultiHeadAttention` expects full input projections and weight matrices. `FusedScaledDotProductAttention` in GoMLX receives separate, pre-projected 4D Query, Key, and Value tensors (`[B, H, S, D]` or `[B, S, H, D]`).
    2. **ONNX Runtime Dynamic Graph Fusion**: When `FusedScaledDotProductAttention` is constructed using standard ONNX graph operations (`MatMul`, `Mul`, `Add`/`Where`, `Softmax`), ONNX Runtime's session optimizer (`AttentionFusion` transformer) automatically detects the attention sub-graph at runtime and fuses it into native execution provider kernels (such as cuDNN FlashAttention on GPU or SIMD MHA on CPU).
    3. **Portability**: Generating standard ONNX nodes preserves 100% numerical portability across all ONNX Runtime execution providers (CPU, CUDA, DirectML, OpenVINO) without relying on provider-specific contrib operator schema variations.
- **Layouts Supported**: Both `AttentionAxesLayoutBHSD` (`[B, H, S, D]`) and `AttentionAxesLayoutBSHD` (`[B, S, H, D]`).
- **Features Implemented**:
  - **Grouped Query Attention (GQA)**: Automatically expands Key and Value heads when `numHeadsKV < numHeadsQ`.
  - **Custom Scale**: Custom scale factor or default \(1 / \sqrt{\text{headDim}}\).
  - **Causal Masking**: Adds lower-triangular causal mask with large negative score offsets (`-1e9`).
  - **Boolean / Float Attention Mask**: Full support for boolean masks (using ONNX `Where`) and additive score masks (with layout auto-alignment for 2D, 3D, and 4D masks).
  - **Attention Bias**: ALiBi / relative-position additive score bias (supporting 2D, 3D, and 4D bias shapes).
  - **Per-Batch Sequence Length Tensors (`QuerySeqLen` / `KeyValueSeqLen`)**: Supported via `Iota` + `LessThan` index sequence masking.
- **Shortcomings & Limitations**:
  - **Fused VJP (`FusedScaledDotProductAttentionVJP`)**: Fused backward pass returns `ErrNotImplemented`. GoMLX automatically uses decomposed attention for gradient calculation during training.

---

### 2.6 `FusedAttentionQKVProjection`
- **GoMLX Interface**:
  ```go
  FusedAttentionQKVProjection(
      x, wQKV, biasQ, biasK, biasV Value,
      queryDim, keyValueDim int) (query, key, value Value, err error)
  ```
- **ONNX Operator Mapping**: Handles inputs of rank \(N \ge 2\) (2D, 3D, 4D). Flattens leading dimensions into `[flatBatch, inFeatures]`, applies `DotGeneral` (`x @ wQKV`), ONNX `Slice` to split into Query, Key, and Value tensors, optional ONNX `Add` for per-projection biases, and reshapes outputs back to original leading dimensions `[batchDims..., queryDim/keyValueDim]`.

---

### 2.7 `FusedQuantizedDense`
- **GoMLX Interface**:
  ```go
  FusedQuantizedDense(x, weight, bias Value, options FusedQuantizedDenseConfig) (Value, error)
  ```
- **ONNX Operator Mapping**: Validates quantization metadata via `shapeinference.FusedQuantizedDenseWithInfo`.
  - **Packed 4-bit `WeightQuantization.PackedDType == Uint4` (`DenseLayoutOutputsInput`, `Float32`/`Float16` `x`, per-row power-of-2 `block_size >= 16` dividing `K`)**: Lowers `QuantLinear` directly to `com.microsoft.MatMulNBits` (omitting `zero_points` when constant scalar `8`) and `QuantNF4` (`block_size <= 256`) directly to `com.microsoft.MatMulBnb4` (`quant_type=1`, swapping nibbles to high-nibble-first order), followed by optional `addBiasBroadcast` and `FusedActivation`. Keeps weights 4-bit in memory without constant-folding to dense floats.
  - **Pre-quantized 8-bit `XQuantization` (`QuantLinear`, unblocked along `K`)**: For `(Uint8, Uint8)`, `(Uint8, Int8)`, and `(Int8, Int8)` with dtype-matching zero points, lowers directly to ONNX `MatMulInteger` + optional `Int32` pre-scale bias + `Cast(Float32)` + `Mul(xScale * wScale)` + optional float post-scale bias + optional `FusedActivation` (which ORT fuses into `com.microsoft.MatMulIntegerToFloat`). Uses exact `Int32` algebraic corrections for per-row `a_zero_point` and CUDA `Int8 × Int8` per-channel `b_zero_point` (which ORT's `MatMulInteger` kernels restrict to scalar zero points).
  - **Weight-only `QuantLinear` (`XQuantization == nil`, `Int8`/`Uint8`)**: Expands scalar/per-channel/2D block `Scale` and `ZeroPoint` (`BlockAxis` `0` and `1`), dequantizes weights using `floatWeight = (float32(weight) - float32(zeroPoint)) * float32(scale)`, casts to `x`'s float DType if needed, and delegates to `FusedDense` (supporting both `DenseLayoutInputOutputs` and `DenseLayoutOutputsInput`).
- **Shortcomings & Limitations**:
  - `QuantGGML`, non-`Uint4` `PackedDType`, non-packed `QuantNF4`, `Int8 × Uint8` `XQuantization`, K-blocked `XQuantization`, `OutputQuantization`, and `FusedQuantizedDenseVJP` return `ErrNotImplemented`.

---

### 2.8 `FusedTopK`
- **GoMLX Interface**:
  ```go
  FusedTopK(x Value, k int, cfg FusedTopKConfig) (values, indices Value, err error)
  ```
- **ONNX Operator Mapping**: Normalizes negative `cfg.Axis` (`axis + rank`), emits standard ONNX `TopK(x, [k])` with `axis`, `largest = 1` (`0` when `cfg.Smallest` is true), and `sorted = 1` (which also guarantees lower-index tie-breaking per the ONNX `TopK` specification), and casts the `Int64` index output to GoMLX's `Int32` index DType.
- **DType Handling**: Supports static and dynamic shapes across all sortable numeric DTypes. DTypes lacking native ORT CPU/CUDA `TopK` kernels are mapped via order-preserving transformations before `TopK` (`BFloat16` <-> `Float32`, `Uint16` <-> `Int32`, `Uint32` <-> `Int64`, and `Uint64` via sign-bit flip `x ^ (1 << 63)` <-> `Int64`).

---

### 2.9 `QuantizedGather`
- **Shortcomings & Limitations**:
  - Not implemented directly in `compute-onnx` (including `xQuantization == nil` sub-byte unpacking, `QuantLinear`, `QuantNF4`, and `QuantGGML`, which uses `llama.cpp` / `ggml` block formats absent from standard ONNX). Returns `ErrNotImplemented` to trigger GoMLX's decomposed path.

---

## 3. Other ONNX Fused Operations for Future Consideration

The ONNX standard specification (and the `com.microsoft` ONNX Runtime execution provider extension domain) includes additional fused operators that could be considered for future GoMLX `compute.Backend` interface extensions:

### 3.1 Normalization Operators
- **`GroupNormalization`** (Standard ONNX opset 18+):
  - Normalizes channels within groups (used heavily in diffusion models like Stable Diffusion).
  - Standard ONNX op: `GroupNormalization(X, num_groups, scale, bias)`.
- **`RMSNormalization` / `RmsNorm`** (`com.microsoft` domain):
  - Root Mean Square Layer Normalization used in modern LLMs (LLaMA, Mistral, Gemma).
  - Formula: \(y = \frac{x}{\sqrt{\text{Mean}(x^2) + \epsilon}} \cdot \gamma\).
- **`SkipLayerNormalization`** (`com.microsoft` domain):
  - Fuses elementwise `Add(X, skip)` + `LayerNormalization` (standard transformer residual connection block).

### 3.2 Activation & Math Fused Operators
- **`FastGelu` / `BiasGelu`** (`com.microsoft` domain):
  - Fuses bias addition + GELU activation into a single kernel (`BiasGelu(X, bias)`).
- **`BiasGeluGrad` / `GeluGrad`** (`com.microsoft` domain):
  - Backward pass fused gradient kernels for GELU.
- **`QuickGelu`** (`com.microsoft` domain):
  - Fast approximation of GELU using Sigmoid: \(x \cdot \text{Sigmoid}(1.702 \cdot x)\) (used in CLIP models).
- **`BiasRelu` / `BiasSilu`** (`com.microsoft` domain):
  - Fuses bias addition with ReLU or SiLU activations.

### 3.3 Matrix Multiplication & Convolution Fused Operators
- **`FusedMatMul` / `MatMulAdd`** (`com.microsoft` domain):
  - Fuses matrix multiplication with transpose flags, alpha/beta scaling, and additive bias.
- **`QLinearMatMul` / `QLinearConv`** (Standard ONNX opset 10+):
  - Quantized matrix multiplication and convolution operating directly on int8/uint8 inputs and outputs without explicit dequantization to float.
- **`MatMulNBits`** (`com.microsoft` domain):
  - Native 4-bit / 2-bit weight-only quantized matrix multiplication kernel optimized for LLM inference on CPU and CUDA.
- **`ConvAdd` / `FusedConv`** (`com.microsoft` domain):
  - Fuses Convolution + Bias Addition + Activation (`Relu`/`Elementwise`).

### 3.4 Attention & Transformer Blocks
- **`MultiHeadAttention` / `PackedAttention`** (`com.microsoft` domain):
  - Fuses Q/K/V projections, relative position embeddings, causal/padding masking, and scaled dot product attention into a single CUDNN / FlashAttention kernel.
- **`RotaryEmbedding` (RoPE)** (`com.microsoft` domain):
  - Fuses rotary position embedding calculations (\(\cos\) and \(\sin\) frequency rotations) directly into Q and K tensors before attention.

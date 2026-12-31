## v0.1.50 - 2026-12-31

## v0.1.49 - 2026-12-29

## v0.1.48 - 2026-12-28

## v0.1.47 - 2026-12-26

## v0.1.46 - 2026-12-17

## Unreleased

- 2026-12-17:
  - `internal/graph/ops_quantized_dense_packed4.go`, `internal/graph/ops_quantized_dense.go`, `ops_fused_test.go`:
    - Added packed 4-bit `FusedQuantizedDense` lowering (`WeightQuantization.PackedDType == Uint4`, `DenseLayoutOutputsInput`, `Float32`/`Float16` activations) directly to native `com.microsoft.MatMulNBits` (for `QuantLinear`) and `com.microsoft.MatMulBnb4` (`quant_type=1`, for `QuantNF4`), preserving 4-bit weights in memory without unpacking/constant-folding to dense float matrices. Added `TestFusedQuantizedDensePacked4BitONNXOps`.
    - On `Xenova/convnext-tiny-224`: `q4` preserves all `36/36` `MatMulNBits` nodes (`1,315 → 559` total nodes), cuts CPU Peak MaxRSS from 3.4 GiB to **1.4 GiB**, speeds up warmup 2.3× (`510 → 225 ms`), and runs at **146.8 ms/batch CPU (0.76× vs Direct ORT 192.4 ms/b)**; `bnb4` is now fully supported (`33/36` native `MatMulBnb4` + 3 cross-row stage-0 layers) at **143.4 ms/batch CPU (0.63× vs Direct ORT 226.4 ms/b)** with **1.4 GiB** Peak MaxRSS.

- 2026-12-16:
  - `internal/graph/ops_quantized_dense.go`, `internal/graph/compile.go`, `ops_fused_test.go`:
    - Extracted `FusedQuantizedDense` into its own file (`ops_quantized_dense.go`) and implemented pre-quantized 8-bit `XQuantization` (`QuantLinear`, unblocked along `K`, `(Uint8, Uint8)`, `(Uint8, Int8)`, `(Int8, Int8)`) by lowering directly to ONNX `MatMulInteger` (enabling ORT's `com.microsoft.MatMulIntegerToFloat` fusion), with exact `Int32` algebraic corrections for per-row `a_zero_point` and CUDA `Int8 × Int8` per-channel `b_zero_point`, pre-scale `Int32` / post-scale float bias broadcasting, and optional fused activation. Also added support for `nil` (empty `""`) optional node inputs in `compile.go`.
    - On `Xenova/convnext-tiny-224` (`q8`, `int8`, `uint8`), CPU inference speeds up **18×** (`6,000 ms` → **324–335 ms/batch**, **2.2×–3.6× faster than Direct ORT**) and CUDA inference speeds up **73×–77×** (`5,214 ms` → **68–71 ms/batch**, **9×–15× faster than Direct ORT**), while cutting Peak MaxRSS from 4.4 GiB to 1.7 GiB.
  - `internal/graph/ops_reducewindow.go`, `ops_fused_test.go`:
    - Lowered full-spatial `ReduceWindow` average pooling (zero padding, unit dilations, and `windowDimensions[i] == inputSpatial[i]` on static spatial dims) directly to ONNX `GlobalAveragePool` instead of `AveragePool`. Combined with `gomlx`'s `HardSigmoidWith` float32-tolerance & `Clamp` fix and `onnx-gomlx`'s `convertGlobalAveragePool` dynamic-batch fix, `onnx-community/mobilenetv3_small_100.lamb_in1k` improves from 1.17× Direct ORT to **0.92× Direct ORT (8% faster than Direct ORT)**, and `GlobalAveragePool` is preserved 1:1 across all vision models (`1/1` on MobileNetV2/V3/V4/HGNetV2, `8/8` on PP-OCRv6).
  - `internal/graph/ops_gather.go`, `gather_test.go`:
    - Added a single-axis full-slice `Gather` fast path (`lowerSingleAxisGather`) lowering `Function.Gather` directly to native ONNX `Gather(operand, indices, axis=k)` (and scalar `Clamp → Clip` for static mapped bounds) instead of transposing `operand` to axis 0 and calling `GatherND`. Combined with `graph.GatherAxis` in `gomlx`/`onnx-gomlx`, this eliminates all runtime transposes on `PaddlePaddle/PP-OCRv6_small_det_onnx`, dropping CPU inference from 2.57 s (1.81× Direct ORT) to **1.21 s (1.03× Direct ORT — full parity)**.
  - `internal/graph/ops_fused.go`, `ops_fused_test.go`:
    - Updated `FusedDense` and `FusedAttentionQKVProjection` to pass 1D trailing-axis bias tensors directly to ONNX `Add` (relying on ONNX's native NumPy-style unidirectional broadcasting) instead of emitting `Reshape → Shape → Concat → Expand` via `broadcastToShape`. Eliminates full-tensor bias broadcast copies and restores ORT's `com.microsoft.BiasGelu` fusion. On `Xenova/convnext-tiny-224`, CPU inference drops from 5.89 s (1.08× Direct ORT) to **4.36 s (0.79× Direct ORT — 26% faster than Direct ORT)**.
  - `internal/graph/ops_binary.go`, `clamp_test.go`:
    - Lowered `Function.Clamp` with scalar `min`/`max` bounds on ORT-supported dtypes (`Float32`, `Float64`, `Float16`, `Int8`, `Uint8`, `Int32`, `Uint32`, `Int64`, `Uint64`) to a single ONNX `Clip` node instead of `Max` + `Min` (keeping `Max` + `Min` fallback for elementwise bounds and `BFloat16`), enabling ORT's `ConvActivationFusion` / `NchwcTransformer` to fuse `Conv + Clip` (e.g. ReLU6). On `onnx-community/mobilenet_v2_1.0_224` (with constant weights), this speeds up CPU inference 4.5× (59.8 ms → 13.2 ms/batch, matching Direct ORT's 12.0 ms/batch).
  - `internal/graph/ops_convgeneral.go`, `conv_transpose_test.go`:
    - Lowered `Function.ConvGeneral` with `inputDilations > 1` (when `strides == 1`, `batchGroupCount == 1`, 1D–3D spatial axes, and paddings representable by ONNX `ConvTranspose` `pads`/`output_padding`) directly to ONNX `ConvTranspose` instead of materializing 6D zero-insertion via `Pad` + `Conv` (preserving the `Pad` + `Conv` fallback for general combinations). On `PaddlePaddle/PP-OCRv6_small_det_onnx`, this cuts the two upsampling layers from ~76 ms to ~2.3 ms/batch (~2× end-to-end CPU speedup).

## v0.1.45 - 2026-12-15

## v0.1.44 - 2026-12-14

## Unreleased

- 2026-12-14:
  - `backend.go`, `profile.go`, `internal/engine/profiler.go`, `internal/engine/{native,web}/executable.go`, `internal/graph/{builder,node,function,compile}.go`:
    - Implemented experimental `Builder.{PushAnnotation,PopAnnotation,CurrentAnnotation}`, populating `onnx.NodeProto.Name` with inspected annotation labels, and implemented `profile.BackendProfiler` (`Capabilities.Profiling`: `Annotations`, `RuntimeToggle`, `OpTimers`, `Timeline`) directly on `Executable` via `engine.ExecProfiler` (preserving `*Executable` type identity for `SaveModel` and `onnx_printer`), recording execution-level spans for both native and web targets. Verified with `backendtest.TestProfiling`.
  - `internal/graph/ops_fused.go`:
    - Implemented `compute.ActivationSoftplus` (including configurable `Beta`, casting `BFloat16` and non-CUDA `Float16` through `Float32`, and decomposing non-CUDA `Float64` via the numerically stable `max(z, 0) + log1p(exp(-|z|))` identity).
  - `internal/engine/web/executable.go`:
    - Serialized concurrent `Executable.Execute` calls with a mutex to prevent `onnxruntime-web` `"Session already started"` / `"Session mismatch"` errors under concurrent execution.

## v0.1.43 - 2026-12-13

## v0.1.42 - 2026-12-07

## v0.1.41 - 2026-12-06

## v0.1.40 - 2026-12-05

## v0.1.39 - 2026-12-04

## v0.1.38 - 2026-12-01

- 2026-12-01:
  - Added configurable ONNX target opset version (`opset=<N>`, aliases `opset_version=<N>` / `opsetversion=<N>`, default `21`, minimum `21`) via backend config and `Backend.OpsetVersion()` / `Backend.SetOpsetVersion(int64)` (`backend.go`, `backend_native.go`, `backend_wasm.go`, `internal/graph/builder.go`, `internal/graph/compile.go`), automatically matching ONNX IR versions (`<=21 → 9`, `22 → 10`, `23 → 11`, `>=24 → 12`).
  - Updated `FusedLayerNorm` to the `compute.FusedLayerNormConfig` signature (`internal/graph/ops_fused.go`), adding `GammaOffset` support and dynamic ONNX Opset 23 `RMSNormalization` lowering when `config.RMSNorm && opset >= 23` (returning `compute.ErrNotImplemented` for `opset < 23`).
  - Updated `github.com/gomlx/compute` dependency to `v0.1.37-0.20261201093642-4b42de5397c1` and documented opset configuration in `docs/Opsets.md` and `README.md`.

## v0.1.37 - 2026-11-29

## v0.1.36, v0.1.35 - 2026/11/28

## v0.1.34 - 2026/11/24

## v0.1.33 - 2026/11/21

- 2026-11-20:
  - Implemented safe concurrent backend finalization and weak `Executable` tracking (`backend.go`, `backend_native.go`, `backend_wasm.go`, `internal/engine/{native,web}/{executable,buffer}.go`):
    - Added `xsync.Lifecycle` on `Backend` and `Executable` so `Backend.Finalize()` waits for in-flight executions/compilations/transfers and subsequent calls on derived `Builder`, `Executable`, and `Buffer` objects return `compute.ErrBackendFinalized`.
    - Added `xsync.WeakTracker[Executable]` on `Backend` so `Backend.Finalize()` immediately destroys all live ONNX Runtime sessions and GPU weights instead of waiting for GC.
    - Added `TestFinalize` invoking `backendtest.TestFinalize` (`backend_test.go`).

## v0.1.32 - 2026/11/19

- 2026-11-18:
  - Implemented `Expm1` by lowering it to `Exp(x) - 1` (ONNX native `Expm1` requires Opset 29; backend targets Opset 21), and implemented `IsFinite` using ONNX `IsInf` and `IsNaN` (`!(IsInf(x) || IsNaN(x))`); registered both operations for ONNX Runtime backend capability checks (`internal/graph/ops.go`, `internal/graph/ops_unary.go`).
  - Documented ONNX Opset 21 targeting and future Opset 29 roadmap (`Expm1`, `Log1p`) in `docs/Opsets.md` and `README.md`, and updated `github.com/gomlx/compute` dependency.

## v0.1.31 - 2026/11/17

- 2026-11-17:
  - Updated `RNGBitGenerator(state, shape, algorithm)` (`backend.go`, `internal/graph/ops_rng.go`, `ops_fused_test.go`) for `compute.RNGAlgorithm`: supports canonical Steele `RNGSplitMix64` (`DefaultRNGAlgorithm` on standard EPs), OpenXLA-exact `RNGThreeFry` (`ThreeFry2x32-20`), and pure 32-bit `[4]uint32` `ThreeFry2x32-20` as `RNGDefault` on `WebGPU` (avoiding `Uint64` GPU buffers); disabled `OpTypeRNGBitGenerator` capability on `MIGraphX`.
  - Renamed `Function.QuantizedEmbeddingLookup` stub to `QuantizedGather(x, indices, xQuantization)` (`internal/graph/ops_fused.go`, `docs/fused_ops.md`), updated `Slice`/`Gather` comments (`internal/graph/{ops_special,ops_gather}.go`), and bumped `github.com/gomlx/compute` dependency.

- 2026-11-16:
  - Added GitHub Actions CI workflow `.github/workflows/windows_amd64_tests.yaml` for `windows/amd64`.
  - Added Windows support in `internal/ort` (`ort_windows.go`, `cuda_copy_windows.go`, `hip_sync_windows.go`, `ORT_API_CALL` in `ort_wrapper.c`, build tags on `cuda_copy.go` and `hip_sync.go`, and cross-platform library path lookup in `ort_test.go`).

## v0.1.30 - 2026/11/15

- 2026-11-15:
  - Added GitHub Actions CI workflows under `.github/workflows/` for `linux/amd64` (native CPU + WASM via `wasmbrowsertest`), `linux/arm64`, and `darwin/arm64` (`macos-latest`).
  - Cleared `AxisNames` on runtime output/buffer shapes (`internal/engine/{native,web}/{executable,buffer}.go`) so concrete `Buffer.Shape()` values match `shapes.Make(...)` without retaining symbolic dynamic axis names (fixing `TestCompliance/DynamicOps/DynamicRNGBitGenerator`).

## v0.1.29 - 2026/11/14

- 2026-11-14:
  - Implemented `Function.ConstantFromBuffer` (`backend.go`, `internal/graph/{builder,function}.go`) reading direct host or device buffer contents directly into constant ONNX nodes and finalizing `buf` when `donate == true`.
  - Replaced `shapes.AnonymousAxis` (`"?"`), `Backend.UniqueAxisName`, and `Function.NameAnonymousDynamicAxes` with `shapes.UniqueAxisName`, `shapes.IsGeneratedAxisName`, and `shapes.AxisNamesCompatible` (`backend.go`, `internal/graph/{builder,compile,function,save,ops_*}.go`, `cmd/onnx_printer/main.go`). `#`-prefixed generated axes on ONNX graph inputs/outputs are encoded as unset `TensorShapeProto.Dimension` entries (round-tripped via `shapes.UniqueAxisName("#onnx")`), and `Executable.Execute` skips cross-parameter binding enforcement for `#`-prefixed axes so ORT validates concrete runtime compatibility.
  - Expanded operator and dynamic-shape support for full `hugot` / `onnx-gomlx` compatibility (PR #23):
    - Implemented `IsNaN` (`compute.OpTypeIsNaN` in `internal/graph/ops_unary.go` and `internal/graph/ops.go`) across `Float16`, `BFloat16`, `Float32`, and `Float64`.
    - Added `ConvGeneral` support for `inputDilations > 1` (e.g. transposed convolutions) and negative `paddings` via `Pad` / `DynamicPad`, as well as zero-sized static output shapes (`internal/graph/ops_convgeneral.go`).
    - Added `Gather` support for `sliceSizes[axis] > 1` and `sliceSizes[axis] == 0` on mapped axes via single-`GatherND` coordinate grid expansion, along with `shapeinference.Gather` validation, dynamic `indexVectorAxis == rank` reshaping, dynamic operand index clamping, and `shapes.AnonymousAxis` (`"?"`) support (`internal/graph/ops_gather.go`).
    - Added `Where` support for `dtypes.Bool` via `Uint8` casts around ONNX `Where` (preserving multidirectional broadcasting and anonymous dynamic axes), handled zero-sized target shapes in `BroadcastInDim` / `DynamicBroadcastInDim`, and fixed `DynamicReshape` when reshaping dynamic inputs to static target shapes (`internal/graph/ops_special.go`).
    - Cloned caller slices/arrays in `Function.Constant` (`internal/graph/function.go`, via `dtypes.CloneAnySlice`) so subsequent caller mutations do not corrupt deferred ONNX constant serialization, registered `compute.OpTypeParameter` and `compute.OpTypeConstant` in `internal/graph/ops.go`, and moved generic dynamic-shape tests into `compute/support/backendtest/dynamic.go`.
    - Added dynamic output shape support (and fixed zero-sized static output handling) in `RNGBitGenerator` (`internal/graph/ops_rng.go`), rounded float32-emulated integer `ConvGeneral` results before integer cast (`internal/graph/ops_convgeneral.go`), and returned `compute.ErrNotImplemented` in `FusedLayerNorm` (`internal/graph/ops_fused.go`) when `gamma == nil` over dynamic normalized dimensions.

- 2026-11-13:
  - Implemented `FusedTopK` (`compute.OpTypeFusedTopK` in `internal/graph/ops_fused.go`):
    - Lowers `FusedTopK` (`Axis`, `Smallest`, sorted output, lower-index tie-breaking) to ONNX `TopK` with `Int32` index output across static and dynamic shapes and all sortable numeric DTypes (including order-preserving mappings for `BFloat16`, `Uint16`, `Uint32`, and `Uint64`).
  - Implemented `NonZero` (`compute.OpTypeNonZero` in `internal/graph/ops_special.go` and `internal/graph/ops.go`):
    - Supports both `[count, rank]` (`Transpose: false`, default) and `[rank, count]` (`Transpose: true`) output layouts, 0D scalar inputs, and all numeric/boolean DTypes (with exact zero/non-zero conversions for `BFloat16`, `Int8`, `Int16`, `Uint16`, `Uint32`, `Uint64`, and `Float64`).
  - Added unique dynamic axis naming (`Backend.UniqueAxisName`, `Function.KnownDynamicAxisNames`, `Function.NameAnonymousDynamicAxes`) matching `gobackend`:
    - Mints unique `#nonzeros_<id>`, `#conv_<id>`, `#dot_<id>`, `#concat_<id>`, and `#pad_<id>` axis names for data-dependent and derived anonymous dynamic axes so downstream operations share consistent axis identity.
    - Tracks node/axis sources for known dynamic axis names (`Function.resolveDynamicAxisDim1D`), automatically emitting ONNX `Shape(start=axis, end=axis+1)` nodes when `BroadcastInDim`, `DynamicBroadcastInDim`, or `DynamicIota` reference known dynamic axis names without explicit `Value` nodes.
  - Fixed dynamic and anonymous (`?`) axis handling in `ConvGeneral`, `ReduceWindow`, `ArgMinMax`, `Pad`, `Slice`, `DynamicReshape`, `DynamicBroadcastInDim`, `DynamicIota`, `ShapeToONNX`, and `ONNXValueInfoToShape` (`internal/graph/`):
    - Preserved dynamic dimensions and axis names on intermediate NCHW shapes in `ConvGeneral` and `ReduceWindow` (as well as `ArgMinMax` and interior `Pad`), avoiding `shapes.Make` panics when `shapeinference.ConvGeneral` produces dynamic or `shapes.AnonymousAxis` spatial dimensions.
    - Encoded anonymous dynamic axes (`shapes.AnonymousAxis` / unnamed) as unset `TensorShapeProto.Dimension` entries in ONNX rather than synthetic `axis_<i>` `DimParam` symbols, and round-tripped both anonymous dynamic dimensions and zero-sized static dimensions in `ONNXValueInfoToShape`.
  - Fixed `FusedQuantizedDenseConfig.QuantizedMatmuls` -> `FusedQuantizedDenseConfig.QuantizedMatmul`

- 2026-11-12:
  - Updated `FusedQuantizedDense` (`internal/graph/ops_fused.go`) to the new `compute.FusedQuantizedDenseConfig` signature, adding full support for scalar, 1D per-channel, and 2D block (`BlockAxis` `0` and `1`, including non-divisible `BlockSize`) `QuantLinear` scales and zero-points across `DenseLayoutInputOutputs` and `DenseLayoutOutputsInput`.

## v0.1.28 - 2026/11/11

## v0.1.27, v0.1.26, v0.1.25 - 2026/11/10

## v0.1.24 - 2026/11/08

- 2026-11-07:
  - Implemented full `Pad` and `DynamicPad` support (`internal/graph/ops_special.go`):
    - Added interior padding (`Interior > 0` and dynamic `InteriorValue`) by reshaping each interior-padded axis $D_i$ to $(D_i, 1)$, padding the inserted unit axis by $(0, I_i)$ with `fillValue`, reshaping back to $D_i \cdot (1 + I_i)$, and compensating the trailing $I_i$ elements in the end padding ($E_i - I_i$).
    - Added negative edge padding (cropping) support in `Pad` via `Slice` (and `BroadcastInDim` when all input elements along an axis are cropped out) combined with non-negative ONNX `Pad`.
  - Fixed `ShiftLeft`, `ShiftRightLogical`, and `Rem` for signed integer types, and implemented `ShiftRightArithmetic` (`internal/graph/ops_binary.go`, `internal/graph/ops.go`):
    - Cast signed integer inputs (`Int8`, `Int16`, `Int32`, `Int64`) to their unsigned counterparts (`Uint8`, `Uint16`, `Uint32`, `Uint64`) before ONNX `BitShift` and cast back to the signed output DType.
    - Implemented `ShiftRightArithmetic` using logical right shift for unsigned types and two's-complement bitwise inversion (`x < 0 ? ~((~x) >> s) : (x >> s)`) for signed integer types.
    - Enabled `fmod = 1` on ONNX `Mod` for all DTypes so `Rem` on negative signed integers preserves dividend sign (C/Go/XLA semantics).

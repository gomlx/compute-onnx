// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package graph

import (
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute-onnx/internal/executionprovider"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func quantizationToShapes(opName string, q *compute.Quantization) (*shapeinference.QuantizationShapes, *Node, *Node, error) {
	if q == nil {
		return nil, nil, nil, nil
	}
	qs := &shapeinference.QuantizationShapes{
		Scheme:         q.Scheme,
		Scale:          shapes.Invalid(),
		ZeroPoint:      shapes.Invalid(),
		BlockAxis:      q.BlockAxis,
		BlockSize:      q.BlockSize,
		GGMLType:       q.GGMLType,
		QuantizedDType: q.QuantizedDType,
		PackedDType:    q.PackedDType,
	}
	var scaleNode, zpNode *Node
	if q.Scale != nil {
		var ok bool
		scaleNode, ok = q.Scale.(*Node)
		if !ok {
			return nil, nil, nil, errors.Errorf("%s: quantization Scale must be a valid onnxruntime node", opName)
		}
		qs.Scale = scaleNode.shape
	}
	if q.ZeroPoint != nil {
		var ok bool
		zpNode, ok = q.ZeroPoint.(*Node)
		if !ok {
			return nil, nil, nil, errors.Errorf("%s: quantization ZeroPoint must be a valid onnxruntime node", opName)
		}
		qs.ZeroPoint = zpNode.shape
	}
	return qs, scaleNode, zpNode, nil
}

func expandWeightQuantParam(f *Function, param *Node, layout shapeinference.BlockParamLayout, d0, d1 int) (compute.Value, error) {
	paramFloat, err := f.ConvertDType(param, dtypes.Float32)
	if err != nil {
		return nil, err
	}
	pNode := paramFloat.(*Node)
	if pNode.shape.Rank() == 2 && pNode.shape.Dimensions[0] == d0 && pNode.shape.Dimensions[1] == d1 {
		return paramFloat, nil
	}
	numRowBlocks := (d0 + layout.RowBlockSize - 1) / layout.RowBlockSize
	numColBlocks := layout.NumColBlocks
	val4D, err := f.Reshape(paramFloat, numRowBlocks, 1, numColBlocks, 1)
	if err != nil {
		return nil, err
	}
	target4D := shapes.Make(dtypes.Float32, numRowBlocks, layout.RowBlockSize, numColBlocks, layout.ColBlockSize)
	bcast4D, err := f.BroadcastInDim(val4D, target4D, []int{0, 1, 2, 3})
	if err != nil {
		return nil, err
	}
	fullRows := numRowBlocks * layout.RowBlockSize
	fullCols := numColBlocks * layout.ColBlockSize
	expanded, err := f.Reshape(bcast4D, fullRows, fullCols)
	if err != nil {
		return nil, err
	}
	if fullRows != d0 || fullCols != d1 {
		expanded, err = f.Slice(expanded, []int{0, 0}, []int{d0, d1}, []int{1, 1})
		if err != nil {
			return nil, err
		}
	}
	return expanded, nil
}

// mulBroadcast emits a single ONNX Mul node relying on ONNX's native NumPy-style broadcasting.
func mulBroadcast(f *Function, lhs, rhs *Node, outShape shapes.Shape) *Node {
	return f.addNode(&Node{
		opType: "Mul",
		inputs: []*Node{lhs, rhs},
		shape:  outShape,
	})
}

// subBroadcast emits a single ONNX Sub node relying on ONNX's native NumPy-style broadcasting.
func subBroadcast(f *Function, lhs, rhs *Node, outShape shapes.Shape) *Node {
	return f.addNode(&Node{
		opType: "Sub",
		inputs: []*Node{lhs, rhs},
		shape:  outShape,
	})
}

// FusedQuantizedDense performs fused quantized matmul + optional bias + optional activation.
//
// Supported modes:
//   - Pre-quantized 8-bit activations + weights (options.XQuantization != nil, QuantLinear,
//     unblocked along K): lowered directly to ONNX MatMulInteger + Float32 rescaling + optional
//     bias (Int32 pre-scale or float post-scale) + optional activation.
//   - Weight-only QuantLinear (options.XQuantization == nil, Int8/Uint8 weights): dequantizes
//     weights (constant-folded by ORT for initializer weights) and delegates to FusedDense.
func (f *Function) FusedQuantizedDense(x, weight, bias compute.Value, options compute.FusedQuantizedDenseConfig) (compute.Value, error) {
	xNode, ok1 := x.(*Node)
	wNode, ok2 := weight.(*Node)
	if !ok1 || !ok2 {
		return nil, errors.New("FusedQuantizedDense: inputs must be valid onnxruntime nodes")
	}

	var biasNode *Node
	var biasShape shapes.Shape
	if bias != nil {
		var ok bool
		biasNode, ok = bias.(*Node)
		if !ok {
			return nil, errors.New("FusedQuantizedDense: bias must be a valid onnxruntime node")
		}
		biasShape = biasNode.shape
	}

	wqShapes, wScaleNode, wZPNode, err := quantizationToShapes("FusedQuantizedDense", options.WeightQuantization)
	if err != nil {
		return nil, err
	}
	xqShapes, xScaleNode, xZPNode, err := quantizationToShapes("FusedQuantizedDense", options.XQuantization)
	if err != nil {
		return nil, err
	}
	oqShapes, _, _, err := quantizationToShapes("FusedQuantizedDense", options.OutputQuantization)
	if err != nil {
		return nil, err
	}

	info, err := shapeinference.FusedQuantizedDenseWithInfo(xNode.shape, wNode.shape, biasShape, shapeinference.QuantizedDenseConfigShapes{
		WeightQuantization: wqShapes,
		XQuantization:      xqShapes,
		OutputQuantization: oqShapes,
		QuantizedMatmul:    options.QuantizedMatmul,
		Activation:         options.Activation,
		WeightLayout:       options.WeightLayout,
	})
	if err != nil {
		return nil, err
	}

	if options.OutputQuantization != nil {
		return nil, errors.Wrap(compute.ErrNotImplemented, "FusedQuantizedDense: OutputQuantization is not supported for onnxruntime backend")
	}

	// Packed 4-bit weights (PackedDType == Uint4, Uint8 storage) -> native com.microsoft.MatMulNBits
	// (QuantLinear) or com.microsoft.MatMulBnb4 (QuantNF4), keeping weights 4-bit in memory.
	if options.WeightQuantization.PackedDType != dtypes.InvalidDType {
		return f.lowerFusedQuantizedDensePacked4Bit(
			xNode, wNode, biasNode,
			wScaleNode, wZPNode,
			options, info,
		)
	}

	if options.WeightQuantization.Scheme != compute.QuantLinear {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "FusedQuantizedDense: scheme %v not supported for onnxruntime backend", options.WeightQuantization.Scheme)
	}
	if wNode.shape.DType != dtypes.Int8 && wNode.shape.DType != dtypes.Uint8 {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "FusedQuantizedDense: weight DType %s not supported for onnxruntime backend", wNode.shape.DType)
	}
	if wZPNode != nil && (wZPNode.shape.DType == dtypes.Int2 || wZPNode.shape.DType == dtypes.Uint2 || wZPNode.shape.DType == dtypes.Int4 || wZPNode.shape.DType == dtypes.Uint4) {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "FusedQuantizedDense: ZeroPoint DType %s not supported for onnxruntime backend", wZPNode.shape.DType)
	}

	if options.XQuantization != nil {
		return f.lowerFusedQuantizedDensePreQuantized(
			xNode, wNode, biasNode,
			xScaleNode, xZPNode,
			wScaleNode, wZPNode,
			options, info,
		)
	}

	d0, d1 := wNode.shape.Dimensions[0], wNode.shape.Dimensions[1]

	// Dequantize weights: floatWeight = (float32(weight) - float32(zeroPoint)) * float32(scale)
	wFloat, err := f.ConvertDType(wNode, dtypes.Float32)
	if err != nil {
		return nil, errors.Wrap(err, "FusedQuantizedDense: converting weight to float32 failed")
	}

	if wZPNode != nil {
		zpExpanded, err := expandWeightQuantParam(f, wZPNode, info.WeightZeroPointLayout, d0, d1)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: expanding zeroPoint failed")
		}
		wFloat, err = f.Sub(wFloat, zpExpanded)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: sub zeroPoint failed")
		}
	}

	if wScaleNode != nil {
		scaleExpanded, err := expandWeightQuantParam(f, wScaleNode, info.WeightScaleLayout, d0, d1)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: expanding scale failed")
		}
		wFloat, err = f.Mul(wFloat, scaleExpanded)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: mul scale failed")
		}
	}

	if info.FloatComputeDType != dtypes.Float32 {
		wFloat, err = f.ConvertDType(wFloat, info.FloatComputeDType)
		if err != nil {
			return nil, errors.Wrapf(err, "FusedQuantizedDense: converting dequantized weight to %s failed", info.FloatComputeDType)
		}
	}

	return f.FusedDense(xNode, wFloat, bias, compute.DenseConfig{
		Activation:   options.Activation,
		WeightLayout: options.WeightLayout,
	})
}

// lowerFusedQuantizedDensePreQuantized lowers pre-quantized 8-bit QuantLinear FusedQuantizedDense
// (unblocked along K) directly to ONNX MatMulInteger + Float32 rescaling + optional bias + activation.
//
// ORT fuses MatMulInteger + Cast(Float32) + Mul(scale) + Add(bias) into com.microsoft.MatMulIntegerToFloat
// (using MLAS INT8 SIMD GEMM on CPU).
func (f *Function) lowerFusedQuantizedDensePreQuantized(
	xNode, wNode, biasNode *Node,
	xScaleNode, xZPNode *Node,
	wScaleNode, wZPNode *Node,
	options compute.FusedQuantizedDenseConfig,
	info shapeinference.QuantizedDenseInfo,
) (compute.Value, error) {
	if options.XQuantization.Scheme != compute.QuantLinear {
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"FusedQuantizedDense: XQuantization scheme %v not supported for onnxruntime backend", options.XQuantization.Scheme)
	}
	if xNode.shape.DType != dtypes.Uint8 && xNode.shape.DType != dtypes.Int8 {
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"FusedQuantizedDense: XQuantization x DType %s not supported for onnxruntime backend", xNode.shape.DType)
	}
	// ONNX Runtime implements MatMulInteger / MatMulIntegerToFloat for (uint8, uint8),
	// (uint8, int8), and (int8, int8), but NOT (int8, uint8).
	if xNode.shape.DType == dtypes.Int8 && wNode.shape.DType == dtypes.Uint8 {
		return nil, errors.Wrap(compute.ErrNotImplemented,
			"FusedQuantizedDense: ONNX Runtime MatMulInteger does not support Int8 x Uint8")
	}

	K, N := info.K, info.N

	// MatMulInteger sums across the entire K axis once, so require unblocked K scales/zero-points.
	wScaleKBlock := info.WeightScaleLayout.RowBlockSize
	wZPKBlock := info.WeightZeroPointLayout.RowBlockSize
	if options.WeightLayout == compute.DenseLayoutOutputsInput {
		wScaleKBlock = info.WeightScaleLayout.ColBlockSize
		wZPKBlock = info.WeightZeroPointLayout.ColBlockSize
	}
	if wScaleKBlock != K || info.XScaleLayout.ColBlockSize != K {
		return nil, errors.Wrap(compute.ErrNotImplemented,
			"FusedQuantizedDense: K-blocked XQuantization is not supported for ONNX MatMulInteger")
	}
	if wZPNode != nil && wZPKBlock != K {
		return nil, errors.Wrap(compute.ErrNotImplemented,
			"FusedQuantizedDense: K-blocked weight ZeroPoint is not supported for ONNX MatMulInteger")
	}
	if xZPNode != nil && info.XZeroPointLayout.ColBlockSize != K {
		return nil, errors.Wrap(compute.ErrNotImplemented,
			"FusedQuantizedDense: K-blocked activation ZeroPoint is not supported for ONNX MatMulInteger")
	}

	// ONNX MatMulInteger requires a_zero_point to match A's dtype and b_zero_point to match B's dtype.
	if xZPNode != nil && xZPNode.shape.DType != xNode.shape.DType {
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"FusedQuantizedDense: XQuantization ZeroPoint DType %s does not match x DType %s for ONNX MatMulInteger",
			xZPNode.shape.DType, xNode.shape.DType)
	}
	if wZPNode != nil && wZPNode.shape.DType != wNode.shape.DType {
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"FusedQuantizedDense: WeightQuantization ZeroPoint DType %s does not match weight DType %s for ONNX MatMulInteger",
			wZPNode.shape.DType, wNode.shape.DType)
	}

	// Prepare B as [K, N]. For DenseLayoutOutputsInput ([N, K]), transpose to [K, N]
	// (constant-folded by ORT when weights are initializers).
	wMat := wNode
	if options.WeightLayout == compute.DenseLayoutOutputsInput {
		wTrans, err := f.Transpose(wNode, 1, 0)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: transposing weight to [K, N] failed")
		}
		wMat = wTrans.(*Node)
	}

	// Prepare b_zero_point: scalar [] or 1D [N].
	var bZP *Node
	if wZPNode != nil {
		if wZPNode.shape.Size() == 1 {
			if !wZPNode.shape.IsScalar() {
				r, err := f.Reshape(wZPNode)
				if err != nil {
					return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping scalar weight zeroPoint failed")
				}
				bZP = r.(*Node)
			} else {
				bZP = wZPNode
			}
		} else {
			if wZPNode.shape.Rank() != 1 || wZPNode.shape.Dimensions[0] != N {
				r, err := f.Reshape(wZPNode, N)
				if err != nil {
					return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping per-channel weight zeroPoint failed")
				}
				bZP = r.(*Node)
			} else {
				bZP = wZPNode
			}
		}
	}

	// Prepare A and a_zero_point for ONNX MatMulInteger.
	// Note: ORT's MatMulInteger / MatMulIntegerToFloat kernels only accept scalar (or 1-element)
	// a_zero_point. For per-row activation zero points (ActParamPerRow), we run MatMulInteger
	// with no a_zero_point and subtract xZP * sum_k(w - bZP) in Int32, keeping the fast INT8
	// GEMM kernel while preserving exact Int32 arithmetic.
	xRank := xNode.shape.Rank()
	xMat := xNode
	if xRank == 1 {
		r, err := f.Reshape(xNode, 1, K)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping 1D x to [1, K] failed")
		}
		xMat = r.(*Node)
	}

	var aZP *Node
	perRowXZP := false
	if xZPNode != nil {
		switch {
		case xRank == 1 || info.XZeroPointLayout.Kind == shapeinference.ActParamPerTensor:
			if !xZPNode.shape.IsScalar() {
				rz, err := f.Reshape(xZPNode)
				if err != nil {
					return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping scalar x zeroPoint failed")
				}
				aZP = rz.(*Node)
			} else {
				aZP = xZPNode
			}
		case info.XZeroPointLayout.Kind == shapeinference.ActParamPerRow:
			perRowXZP = true
		default:
			return nil, errors.Wrapf(compute.ErrNotImplemented,
				"FusedQuantizedDense: unsupported XZeroPointLayout kind %v", info.XZeroPointLayout.Kind)
		}
	}

	// ORT's CUDA MatMulInteger<int8, int8> kernel only accepts scalar b_zero_point.
	// When running on CUDA with Int8 x Int8 and per-channel [N] b_zero_point, omit b_zero_point
	// from MatMulInteger and subtract sum_k(x - aZP) * bZP in Int32 instead.
	perChannelBZPOnCUDA := f.executionProvider == executionprovider.CUDA &&
		xNode.shape.DType == dtypes.Int8 && wNode.shape.DType == dtypes.Int8 &&
		bZP != nil && bZP.shape.Size() > 1

	// Build MatMulInteger node.
	mmBZP := bZP
	if perChannelBZPOnCUDA {
		mmBZP = nil
	}
	mmInputs := []*Node{xMat, wMat}
	if mmBZP != nil {
		mmInputs = append(mmInputs, aZP, mmBZP) // aZP may be nil -> serialized as ""
	} else if aZP != nil {
		mmInputs = append(mmInputs, aZP)
	}
	accDims := slices.Clone(xMat.shape.Dimensions)
	accDims[len(accDims)-1] = N
	var accAxisNames []string
	if xMat.shape.AxisNames != nil {
		accAxisNames = slices.Clone(xMat.shape.AxisNames)
		accAxisNames[len(accAxisNames)-1] = ""
	}
	accShape := makeShape(dtypes.Int32, accDims, accAxisNames)
	accNode := f.addNode(&Node{
		opType: "MatMulInteger",
		inputs: mmInputs,
		shape:  accShape,
	})

	// Exact Int32 per-channel b_zero_point correction on CUDA Int8 x Int8:
	//   - When aZP == nil (including perRowXZP): subtract rowSum(x) * bZP
	//   - When aZP != nil (scalar): subtract (rowSum(x) - K * aZP) * bZP
	// Combined with the perRowXZP term below (- xZP * colSum(w - bZP)), this gives exact
	// sum_k (x - xZP) * (w - bZP) without needing a separate K * xZP * bZP term.
	if perChannelBZPOnCUDA {
		xI32Val, err := f.ConvertDType(xMat, dtypes.Int32)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: casting x to Int32 for per-channel bZP correction failed")
		}
		rowSumVal, err := f.ReduceSum(xI32Val, xMat.shape.Rank()-1) // [b0, ..., b_{r-2}] Int32
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: reducing x rows for per-channel bZP correction failed")
		}
		rowSum, err := reshapeMatchingLeadingDims(f, rowSumVal.(*Node), xMat, 1) // [..., 1] Int32
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping rowSum(x) failed")
		}
		if aZP != nil {
			aZPI32Val, err := f.ConvertDType(aZP, dtypes.Int32)
			if err != nil {
				return nil, errors.Wrap(err, "FusedQuantizedDense: casting aZP to Int32 failed")
			}
			kScalar, err := f.MakeScalar(int32(K), dtypes.Int32)
			if err != nil {
				return nil, err
			}
			kAZP, err := f.Mul(aZPI32Val, kScalar)
			if err != nil {
				return nil, err
			}
			rowSum = subBroadcast(f, rowSum, kAZP.(*Node), rowSum.shape)
		}
		bZPI32Val, err := f.ConvertDType(bZP, dtypes.Int32)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: casting bZP to Int32 failed")
		}
		bCorr := mulBroadcast(f, rowSum, bZPI32Val.(*Node), accNode.shape)
		accNode = subBroadcast(f, accNode, bCorr, accNode.shape)
	}

	// Exact Int32 per-row activation zero-point correction:
	//   sum_k (x - xZP) * (w - bZP) = sum_k x * (w - bZP) - xZP * sum_k (w - bZP)
	// When w and bZP are constant initializers, ORT constant-folds sum_k(w - bZP) at load time.
	if perRowXZP {
		wI32Val, err := f.ConvertDType(wMat, dtypes.Int32)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: casting weight to Int32 for per-row xZP correction failed")
		}
		wI32 := wI32Val.(*Node)
		if bZP != nil {
			bZPI32Val, err := f.ConvertDType(bZP, dtypes.Int32)
			if err != nil {
				return nil, errors.Wrap(err, "FusedQuantizedDense: casting bZP to Int32 for per-row xZP correction failed")
			}
			wI32 = subBroadcast(f, wI32, bZPI32Val.(*Node), wI32.shape)
		}
		colSumVal, err := f.ReduceSum(wI32, 0) // [N] Int32
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: reducing weight columns for per-row xZP correction failed")
		}
		xZPI32Val, err := f.ConvertDType(xZPNode, dtypes.Int32)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: casting xZP to Int32 for per-row xZP correction failed")
		}
		xZPI32 := xZPI32Val.(*Node)
		if xZPI32.shape.Rank() == xRank-1 {
			xZPI32, err = reshapeMatchingLeadingDims(f, xZPI32, xNode, 1)
			if err != nil {
				return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping per-row xZP for correction failed")
			}
		}
		correction := mulBroadcast(f, xZPI32, colSumVal.(*Node), accNode.shape)
		accNode = subBroadcast(f, accNode, correction, accNode.shape)
	}

	// Pre-scale Int32 bias (added to Int32 accumulator before Cast(Float32) and scaling).
	if biasNode != nil && biasNode.shape.DType == dtypes.Int32 {
		accNode = addBiasBroadcast(f, accNode, biasNode)
	}

	// Cast Int32 accumulator to Float32.
	accF32Val, err := f.ConvertDType(accNode, dtypes.Float32)
	if err != nil {
		return nil, errors.Wrap(err, "FusedQuantizedDense: casting MatMulInteger output to Float32 failed")
	}
	accF32 := accF32Val.(*Node)

	// Prepare wScale in Float32: scalar [] or 1D [N].
	wScaleF32, err := convertToFloat32IfNeeded(f, wScaleNode)
	if err != nil {
		return nil, errors.Wrap(err, "FusedQuantizedDense: converting weight scale to Float32 failed")
	}
	if wScaleF32.shape.Size() == 1 {
		if !wScaleF32.shape.IsScalar() {
			r, err := f.Reshape(wScaleF32)
			if err != nil {
				return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping scalar weight scale failed")
			}
			wScaleF32 = r.(*Node)
		}
	} else if wScaleF32.shape.Rank() != 1 || wScaleF32.shape.Dimensions[0] != N {
		r, err := f.Reshape(wScaleF32, N)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping per-channel weight scale failed")
		}
		wScaleF32 = r.(*Node)
	}

	// Prepare xScale in Float32: scalar [] (per-tensor) or [b0, ..., b_{r-2}, 1] (per-row).
	xScaleF32, err := convertToFloat32IfNeeded(f, xScaleNode)
	if err != nil {
		return nil, errors.Wrap(err, "FusedQuantizedDense: converting activation scale to Float32 failed")
	}
	if info.XScaleLayout.Kind == shapeinference.ActParamPerTensor || xRank == 1 {
		if !xScaleF32.shape.IsScalar() {
			r, err := f.Reshape(xScaleF32)
			if err != nil {
				return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping scalar activation scale failed")
			}
			xScaleF32 = r.(*Node)
		}
	} else if info.XScaleLayout.Kind == shapeinference.ActParamPerRow {
		if xScaleF32.shape.Rank() == xRank-1 {
			// Append trailing size-1 axis so [b0, ..., b_{r-2}, 1] broadcasts cleanly with [b0, ..., b_{r-2}, N].
			xScaleF32, err = reshapeMatchingLeadingDims(f, xScaleF32, xNode, 1)
			if err != nil {
				return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping per-row activation scale failed")
			}
		}
	}

	// Apply combined scale: accF32 * (xScale * wScale).
	var yNode *Node
	if xScaleF32.shape.IsScalar() {
		combShape := wScaleF32.shape // [] or [N]
		combinedScale := mulBroadcast(f, xScaleF32, wScaleF32, combShape)
		yNode = mulBroadcast(f, accF32, combinedScale, accF32.shape)
	} else {
		combinedScale := mulBroadcast(f, xScaleF32, wScaleF32, accF32.shape)
		yNode = mulBroadcast(f, accF32, combinedScale, accF32.shape)
	}

	// Post-scale floating-point bias.
	if biasNode != nil && biasNode.shape.DType != dtypes.Int32 {
		biasF32, err := convertToFloat32IfNeeded(f, biasNode)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: converting float bias to Float32 failed")
		}
		yNode = addBiasBroadcast(f, yNode, biasF32)
	}

	// Restore 1D [N] shape if input x was 1D [K].
	if xRank == 1 {
		r, err := f.Reshape(yNode, N)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: reshaping 1D output to [N] failed")
		}
		yNode = r.(*Node)
	}

	// Optional fused activation (e.g. GELU -> ORT can fuse Add + Gelu into com.microsoft.BiasGelu).
	if options.Activation.Type != compute.ActivationNone {
		actVal, err := f.FusedActivation(yNode, options.Activation)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense: applying activation failed")
		}
		yNode = actVal.(*Node)
	}

	return yNode, nil
}

func convertToFloat32IfNeeded(f *Function, node *Node) (*Node, error) {
	if node.shape.DType == dtypes.Float32 {
		return node, nil
	}
	v, err := f.ConvertDType(node, dtypes.Float32)
	if err != nil {
		return nil, err
	}
	return v.(*Node), nil
}

// reshapeMatchingLeadingDims reshapes node to [ref.Dim(0), ..., ref.Dim(rank-2), lastDim],
// preserving dynamic leading dimensions and axis names from ref.
func reshapeMatchingLeadingDims(f *Function, node, ref *Node, lastDim int) (*Node, error) {
	rank := ref.shape.Rank()
	if !ref.shape.IsDynamic() {
		dims := make([]int, rank)
		copy(dims, ref.shape.Dimensions[:rank-1])
		dims[rank-1] = lastDim
		r, err := f.Reshape(node, dims...)
		if err != nil {
			return nil, err
		}
		return r.(*Node), nil
	}
	specs := make([]compute.DynamicDimensionSpec, rank)
	for i := range rank - 1 {
		d := ref.shape.Dimensions[i]
		if d == shapes.DynamicDim {
			dimVal, err := f.DynamicDimensionSize(ref, i)
			if err != nil {
				return nil, err
			}
			specs[i] = compute.DynamicDimensionSpec{
				Name:  ref.shape.AxisName(i),
				Value: dimVal,
			}
		} else {
			specs[i] = compute.DynamicDimensionSpec{Static: d}
		}
	}
	specs[rank-1] = compute.DynamicDimensionSpec{Static: lastDim}
	r, err := f.DynamicReshape(node, specs...)
	if err != nil {
		return nil, err
	}
	return r.(*Node), nil
}

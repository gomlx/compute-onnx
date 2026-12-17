// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package graph

import (
	"slices"

	"github.com/gomlx/compute"
	onnx "github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// isConstScalarEqual reports whether node is a constant scalar equal to target.
func isConstScalarEqual(node *Node, target float64) bool {
	for node != nil {
		if node.shape.Size() != 1 {
			return false
		}
		switch node.opType {
		case "Identity", "Reshape":
			if len(node.inputs) < 1 {
				return false
			}
			node = node.inputs[0]
		case "Constant":
			switch v := node.flatValue.(type) {
			case []uint8:
				return len(v) == 1 && float64(v[0]) == target
			case []int8:
				return len(v) == 1 && float64(v[0]) == target
			case []int32:
				return len(v) == 1 && float64(v[0]) == target
			case []int64:
				return len(v) == 1 && float64(v[0]) == target
			case []float32:
				return len(v) == 1 && float64(v[0]) == target
			case []float64:
				return len(v) == 1 && v[0] == target
			default:
				return false
			}
		default:
			return false
		}
	}
	return false
}

// lowerFusedQuantizedDensePacked4Bit lowers weight-only 4-bit packed Uint8 FusedQuantizedDense
// (WeightQuantization.PackedDType == Uint4, DenseLayoutOutputsInput) directly to:
//   - com.microsoft.MatMulNBits (for QuantLinear), or
//   - com.microsoft.MatMulBnb4 (for QuantNF4, quant_type=1),
// preserving 4-bit weights in memory without unpacking/constant-folding to dense float matrices.
func (f *Function) lowerFusedQuantizedDensePacked4Bit(
	xNode, wNode, biasNode *Node,
	wScaleNode, wZPNode *Node,
	options compute.FusedQuantizedDenseConfig,
	info shapeinference.QuantizedDenseInfo,
) (compute.Value, error) {
	if options.XQuantization != nil {
		return nil, errors.Wrap(compute.ErrNotImplemented,
			"FusedQuantizedDense: PackedDType with XQuantization is not supported for onnxruntime backend")
	}
	if options.WeightQuantization.PackedDType != dtypes.Uint4 {
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"FusedQuantizedDense: PackedDType %s is not supported for onnxruntime backend (only Uint4)",
			options.WeightQuantization.PackedDType)
	}
	if options.WeightLayout != compute.DenseLayoutOutputsInput {
		return nil, errors.Wrap(compute.ErrNotImplemented,
			"FusedQuantizedDense: PackedDType requires DenseLayoutOutputsInput for onnxruntime backend")
	}
	xDType := xNode.shape.DType
	if xDType != dtypes.Float32 && xDType != dtypes.Float16 {
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"FusedQuantizedDense: PackedDType requires Float32 or Float16 activations for onnxruntime backend, got %s", xDType)
	}

	K, N := info.K, info.N
	blockSize := info.WeightScaleLayout.ColBlockSize
	if info.WeightScaleLayout.RowBlockSize != 1 || blockSize < 16 || (blockSize&(blockSize-1)) != 0 || K%blockSize != 0 {
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"FusedQuantizedDense: PackedDType requires per-row power-of-2 block_size >= 16 dividing K (got rowBlk=%d, colBlk=%d, K=%d)",
			info.WeightScaleLayout.RowBlockSize, blockSize, K)
	}
	numBlocks := K / blockSize

	// Prepare A: rank-1 [K] -> [1, K], reshaped back to [N] at the end.
	xRank := xNode.shape.Rank()
	xMat := xNode
	if xRank == 1 {
		r, err := f.Reshape(xNode, 1, K)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense(packed4): reshaping 1D x failed")
		}
		xMat = r.(*Node)
	}

	// Prepare scales in xDType, flattened to 1D [N * numBlocks].
	scaleCast := wScaleNode
	if scaleCast.shape.DType != xDType {
		c, err := f.ConvertDType(scaleCast, xDType)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense(packed4): casting scales failed")
		}
		scaleCast = c.(*Node)
	}
	scales1DVal, err := f.Reshape(scaleCast, N*numBlocks)
	if err != nil {
		return nil, errors.Wrap(err, "FusedQuantizedDense(packed4): reshaping scales to 1D failed")
	}
	scales1D := scales1DVal.(*Node)

	outDims := slices.Clone(xMat.shape.Dimensions)
	outDims[len(outDims)-1] = N
	var outAxisNames []string
	if xMat.shape.AxisNames != nil {
		outAxisNames = slices.Clone(xMat.shape.AxisNames)
		outAxisNames[len(outAxisNames)-1] = ""
	}
	outShape := makeShape(xDType, outDims, outAxisNames)

	var yNode *Node
	switch options.WeightQuantization.Scheme {
	case compute.QuantLinear:
		// Reshape [N, K/2] Uint8 -> [N, numBlocks, blockSize/2] Uint8 for com.microsoft.MatMulNBits.
		bVal, err := f.Reshape(wNode, N, numBlocks, blockSize/2)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense(MatMulNBits): reshaping packed weights failed")
		}
		bNode := bVal.(*Node)

		mmInputs := []*Node{xMat, bNode, scales1D}
		// In ONNX MatMulNBits, omitted zero_points defaults to 8 (1 << (bits-1)).
		// Only omit zero_points when wZPNode is a constant scalar equal to 8.
		if wZPNode == nil || !isConstScalarEqual(wZPNode, 8) {
			var zp1D *Node
			if wZPNode == nil {
				// compute.QuantLinear nil ZeroPoint means zero-point = 0.
				zeroVal, err := f.MakeScalar(0, xDType)
				if err != nil {
					return nil, err
				}
				zpBcast, err := f.BroadcastInDim(zeroVal, shapes.Make(xDType, N*numBlocks), nil)
				if err != nil {
					return nil, err
				}
				zp1D = zpBcast.(*Node)
			} else {
				zpLayout := info.WeightZeroPointLayout
				if zpLayout.RowBlockSize != 1 || zpLayout.ColBlockSize != blockSize {
					zpExp, err := expandWeightBlockParam(f, wZPNode, zpLayout, N, numBlocks, blockSize, xDType)
					if err != nil {
						return nil, errors.Wrap(err, "FusedQuantizedDense(MatMulNBits): expanding zero_points failed")
					}
					zp1D = zpExp
				} else {
					zpCast := wZPNode
					if zpCast.shape.DType != xDType {
						c, err := f.ConvertDType(zpCast, xDType)
						if err != nil {
							return nil, errors.Wrap(err, "FusedQuantizedDense(MatMulNBits): casting zero_points failed")
						}
						zpCast = c.(*Node)
					}
					r, err := f.Reshape(zpCast, N*numBlocks)
					if err != nil {
						return nil, errors.Wrap(err, "FusedQuantizedDense(MatMulNBits): reshaping zero_points failed")
					}
					zp1D = r.(*Node)
				}
			}
			mmInputs = append(mmInputs, zp1D)
		}

		yNode = f.addNode(&Node{
			opType: "MatMulNBits",
			domain: "com.microsoft",
			inputs: mmInputs,
			shape:  outShape,
			attributes: []*onnx.AttributeProto{
				{Name: "K", Type: onnx.AttributeProto_INT, I: int64(K)},
				{Name: "N", Type: onnx.AttributeProto_INT, I: int64(N)},
				{Name: "bits", Type: onnx.AttributeProto_INT, I: 4},
				{Name: "block_size", Type: onnx.AttributeProto_INT, I: int64(blockSize)},
			},
		})

	case compute.QuantNF4:
		// com.microsoft.MatMulBnb4 supports block_size in {16, 32, 64, 128, 256}.
		if blockSize > 256 {
			return nil, errors.Wrapf(compute.ErrNotImplemented,
				"FusedQuantizedDense(MatMulBnb4): unsupported block_size=%d (must be 16, 32, 64, 128, or 256)", blockSize)
		}
		// Swap nibbles from GoMLX low-nibble-first to MatMulBnb4 high-nibble-first order:
		// (b >> 4) | (b << 4) on Uint8 (relying on ONNX native scalar broadcasting, constant-folded
		// by ORT for initializer weights).
		bFlatVal, err := f.Reshape(wNode, N*(K/2))
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense(MatMulBnb4): flattening packed weights failed")
		}
		fourScalarVal, err := f.MakeScalar(uint8(4), dtypes.Uint8)
		if err != nil {
			return nil, err
		}
		bFlat := bFlatVal.(*Node)
		fourScalar := fourScalarVal.(*Node)
		hiToLo := f.addNode(&Node{
			opType:     "BitShift",
			inputs:     []*Node{bFlat, fourScalar},
			shape:      bFlat.shape,
			attributes: []*onnx.AttributeProto{{Name: "direction", Type: onnx.AttributeProto_STRING, S: []byte("RIGHT")}},
		})
		loToHi := f.addNode(&Node{
			opType:     "BitShift",
			inputs:     []*Node{bFlat, fourScalar},
			shape:      bFlat.shape,
			attributes: []*onnx.AttributeProto{{Name: "direction", Type: onnx.AttributeProto_STRING, S: []byte("LEFT")}},
		})
		bSwapped := f.addNode(&Node{
			opType: "BitwiseOr",
			inputs: []*Node{hiToLo, loToHi},
			shape:  bFlat.shape,
		})

		yNode = f.addNode(&Node{
			opType: "MatMulBnb4",
			domain: "com.microsoft",
			inputs: []*Node{xMat, bSwapped, scales1D},
			shape:  outShape,
			attributes: []*onnx.AttributeProto{
				{Name: "K", Type: onnx.AttributeProto_INT, I: int64(K)},
				{Name: "N", Type: onnx.AttributeProto_INT, I: int64(N)},
				{Name: "block_size", Type: onnx.AttributeProto_INT, I: int64(blockSize)},
				{Name: "quant_type", Type: onnx.AttributeProto_INT, I: 1}, // NF4
			},
		})

	default:
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"FusedQuantizedDense: PackedDType with scheme %v not supported for onnxruntime backend",
			options.WeightQuantization.Scheme)
	}

	// Optional bias (via native ONNX Add broadcasting so ORT can fuse Add + Gelu into BiasGelu).
	if biasNode != nil {
		biasCast := biasNode
		if biasCast.shape.DType != xDType {
			c, err := f.ConvertDType(biasCast, xDType)
			if err != nil {
				return nil, errors.Wrap(err, "FusedQuantizedDense(packed4): casting bias failed")
			}
			biasCast = c.(*Node)
		}
		yNode = addBiasBroadcast(f, yNode, biasCast)
	}

	// Restore 1D [N] shape if input x was 1D [K].
	if xRank == 1 {
		r, err := f.Reshape(yNode, N)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense(packed4): reshaping 1D output to [N] failed")
		}
		yNode = r.(*Node)
	}

	// Optional fused activation.
	if options.Activation.Type != compute.ActivationNone {
		actVal, err := f.FusedActivation(yNode, options.Activation)
		if err != nil {
			return nil, errors.Wrap(err, "FusedQuantizedDense(packed4): applying activation failed")
		}
		yNode = actVal.(*Node)
	}

	return yNode, nil
}

// expandWeightBlockParam expands a scalar or coarser block-granularity ZeroPoint to 1D [N * numBlocks]
// of targetDType (where each block covers blockSize elements along K in [N, K]).
func expandWeightBlockParam(
	f *Function,
	param *Node,
	layout shapeinference.BlockParamLayout,
	N, numBlocks, blockSize int,
	targetDType dtypes.DType,
) (*Node, error) {
	casted := param
	if casted.shape.DType != targetDType {
		c, err := f.ConvertDType(casted, targetDType)
		if err != nil {
			return nil, err
		}
		casted = c.(*Node)
	}
	if casted.shape.Size() == 1 {
		s := casted
		if !s.shape.IsScalar() {
			r, err := f.Reshape(s)
			if err != nil {
				return nil, err
			}
			s = r.(*Node)
		}
		b, err := f.BroadcastInDim(s, shapes.Make(targetDType, N*numBlocks), nil)
		if err != nil {
			return nil, err
		}
		return b.(*Node), nil
	}
	// Coarser per-row or per-block layout: expand to [N, numBlocks] then flatten to [N*numBlocks].
	numRowBlocks := (N + layout.RowBlockSize - 1) / layout.RowBlockSize
	colBlocksPerZP := layout.ColBlockSize / blockSize
	if colBlocksPerZP < 1 || layout.ColBlockSize%blockSize != 0 {
		return nil, errors.Wrapf(compute.ErrNotImplemented,
			"FusedQuantizedDense(MatMulNBits): zeroPoint ColBlockSize=%d is not a multiple of Scale blockSize=%d",
			layout.ColBlockSize, blockSize)
	}
	r4, err := f.Reshape(casted, numRowBlocks, 1, layout.NumColBlocks, 1)
	if err != nil {
		return nil, err
	}
	target4 := shapes.Make(targetDType, numRowBlocks, layout.RowBlockSize, layout.NumColBlocks, colBlocksPerZP)
	b4, err := f.BroadcastInDim(r4, target4, []int{0, 1, 2, 3})
	if err != nil {
		return nil, err
	}
	fullRows := numRowBlocks * layout.RowBlockSize
	fullCols := layout.NumColBlocks * colBlocksPerZP
	exp2, err := f.Reshape(b4, fullRows, fullCols)
	if err != nil {
		return nil, err
	}
	if fullRows != N || fullCols != numBlocks {
		exp2, err = f.Slice(exp2, []int{0, 0}, []int{N, numBlocks}, []int{1, 1})
		if err != nil {
			return nil, err
		}
	}
	flat, err := f.Reshape(exp2, N*numBlocks)
	if err != nil {
		return nil, err
	}
	return flat.(*Node), nil
}

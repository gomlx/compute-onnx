// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxbackend

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestSingleAxisGatherAsONNXGather(t *testing.T) {
	onBackend := backend.(*Backend)
	prevKeep := onBackend.KeepModelProto()
	onBackend.SetKeepModelProto(true)
	defer onBackend.SetKeepModelProto(prevKeep)

	assertNativeGather := func(t *testing.T, exec compute.Executable, wantAxis int64) {
		t.Helper()
		mp := exec.(onnxExecutable).ModelProto()
		if mp == nil {
			t.Fatal("ModelProto is nil")
		}
		var gatherCount, gatherNDCount, transposeCount int
		var gotAxis int64 = -999
		for _, n := range mp.GetGraph().GetNode() {
			switch n.GetOpType() {
			case "Gather":
				gatherCount++
				for _, attr := range n.GetAttribute() {
					if attr.GetName() == "axis" {
						gotAxis = attr.GetI()
					}
				}
			case "GatherND":
				gatherNDCount++
			case "Transpose":
				transposeCount++
			}
		}
		if gatherCount != 1 || gatherNDCount != 0 || transposeCount != 0 {
			t.Fatalf("expected 1 Gather, 0 GatherND, 0 Transpose; got Gather=%d GatherND=%d Transpose=%d",
				gatherCount, gatherNDCount, transposeCount)
		}
		if gotAxis != wantAxis {
			t.Fatalf("expected Gather axis=%d, got %d", wantAxis, gotAxis)
		}
	}

	t.Run("Axis2_DynamicBatch_1DIndices_WithClamping", func(t *testing.T) {
		// Operand: [batch=?, C=2, H=3, W=2], gather along axis=2 with indices [-1, 2, 0, 10] -> clamped [0, 2, 0, 2].
		b := backend.Builder("gather_axis2_dyn")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2, 3, 2}, []string{"batch", "", "", ""}), nil)
		if err != nil {
			t.Fatal(err)
		}
		idx, err := fn.Constant([]int32{-1, 2, 0, 10}, 4, 1)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.Gather(x, idx, 1, []int{0, 1, 3}, []int{2}, []int{2}, []int{shapes.DynamicDim, 2, 1, 2}, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := b.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		assertNativeGather(t, exec, 2)

		// Input [1, 2, 3, 2]: ch0=[[0,1],[2,3],[4,5]], ch1=[[6,7],[8,9],[10,11]]
		inData := []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
		inBuf, err := backend.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, 1, 2, 3, 2))
		if err != nil {
			t.Fatal(err)
		}
		defer inBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, 16)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		want := []float32{
			0, 1, 4, 5, 0, 1, 4, 5,
			6, 7, 10, 11, 6, 7, 10, 11,
		}
		if ok, diff := testutil.IsEqual(want, got); !ok {
			t.Fatalf("Gather(axis=2) mismatch:\n%s", diff)
		}
	})

	t.Run("Axis1_ScalarIndex", func(t *testing.T) {
		b := backend.Builder("gather_axis1_scalar")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 2, 3, 2), nil)
		if err != nil {
			t.Fatal(err)
		}
		idx, err := fn.Constant([]int32{1}, 1)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.Gather(x, idx, 0, []int{0, 1}, []int{1}, []int{1}, []int{2, 1, 2}, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := b.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		assertNativeGather(t, exec, 1)

		inBuf, err := backend.BufferFromFlatData(0, []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, shapes.Make(dtypes.Float32, 2, 3, 2))
		if err != nil {
			t.Fatal(err)
		}
		defer inBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, 4)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		if ok, diff := testutil.IsEqual([]float32{2, 3, 8, 9}, got); !ok {
			t.Fatalf("Gather(axis=1, scalar) mismatch:\n%s", diff)
		}
	})

	t.Run("Axis0_DynamicIndices", func(t *testing.T) {
		b := backend.Builder("gather_axis0_dyn_idx")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 3, 2), nil)
		if err != nil {
			t.Fatal(err)
		}
		idx, err := fn.Parameter("idx", shapes.MakeDynamic(dtypes.Int64, []int{shapes.DynamicDim, 1}, []string{"n", ""}), nil)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.Gather(x, idx, 1, []int{1}, []int{0}, []int{0}, []int{1, 2}, false)
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{y}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := b.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		assertNativeGather(t, exec, 0)

		xBuf, err := backend.BufferFromFlatData(0, []float32{10, 11, 20, 21, 30, 31}, shapes.Make(dtypes.Float32, 3, 2))
		if err != nil {
			t.Fatal(err)
		}
		defer xBuf.Finalize()
		idxBuf, err := backend.BufferFromFlatData(0, []int64{2, 0}, shapes.Make(dtypes.Int64, 2, 1))
		if err != nil {
			t.Fatal(err)
		}
		defer idxBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{xBuf, idxBuf}, []bool{false, false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, 4)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		if ok, diff := testutil.IsEqual([]float32{30, 31, 10, 11}, got); !ok {
			t.Fatalf("Gather(axis=0) mismatch:\n%s", diff)
		}
	})
}

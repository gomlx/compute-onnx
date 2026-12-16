// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxbackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

func TestConvGeneralInputDilationAsConvTranspose(t *testing.T) {
	onBackend := backend.(*Backend)
	prevKeep := onBackend.KeepModelProto()
	onBackend.SetKeepModelProto(true)
	defer onBackend.SetKeepModelProto(prevKeep)

	axes1D := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputChannels:        1,
		InputSpatial:         []int{2},
		KernelOutputChannels: 0,
		KernelInputChannels:  1,
		KernelSpatial:        []int{2},
		OutputBatch:          0,
		OutputChannels:       1,
		OutputSpatial:        []int{2},
	}
	axes2D := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputChannels:        1,
		InputSpatial:         []int{2, 3},
		KernelOutputChannels: 0,
		KernelInputChannels:  1,
		KernelSpatial:        []int{2, 3},
		OutputBatch:          0,
		OutputChannels:       1,
		OutputSpatial:        []int{2, 3},
	}

	assertClose := func(t *testing.T, got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("len mismatch: got %d (%v), want %d (%v)", len(got), got, len(want), want)
		}
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-4 {
				t.Fatalf("mismatch at %d: got %v, want %v", i, got, want)
			}
		}
	}

	assertOpPresence := func(t *testing.T, exec compute.Executable, wantConvTranspose bool) {
		t.Helper()
		mp := exec.(onnxExecutable).ModelProto()
		if mp == nil {
			t.Fatal("ModelProto is nil")
		}
		var ctCount, padCount int
		for _, n := range mp.GetGraph().GetNode() {
			switch n.GetOpType() {
			case "ConvTranspose":
				ctCount++
			case "Pad":
				padCount++
			}
		}
		if wantConvTranspose {
			if ctCount != 1 || padCount != 0 {
				t.Fatalf("expected 1 ConvTranspose and 0 Pad nodes, got ConvTranspose=%d Pad=%d", ctCount, padCount)
			}
		} else {
			if ctCount != 0 {
				t.Fatalf("expected fallback (0 ConvTranspose), got ConvTranspose=%d", ctCount)
			}
		}
	}

	t.Run("2D_Stride2_2x2", func(t *testing.T) {
		// Reversed kernel [[4,3],[2,1]] in ConvGeneral with inputDilations=[2,2], paddings=[1,1],[1,1]
		// matches ConvTranspose with kernel [[1,2],[3,4]], strides=[2,2], pads=[0,0,0,0].
		b := backend.Builder("ct_2d_stride2")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 1, 2, 2}, []string{"batch", "", "", ""}), nil)
		if err != nil {
			t.Fatal(err)
		}
		w, err := fn.Constant([]float32{4, 3, 2, 1}, 1, 1, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.ConvGeneral(x, w, axes2D, []int{1, 1}, [][2]int{{1, 1}, {1, 1}}, []int{2, 2}, []int{1, 1}, 1, 1)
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

		assertOpPresence(t, exec, true)

		inBuf, err := backend.BufferFromFlatData(0, []float32{1, 2, 3, 4}, shapes.Make(dtypes.Float32, 1, 1, 2, 2))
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
		assertClose(t, got, []float32{1, 2, 2, 4, 3, 4, 6, 8, 3, 6, 4, 8, 9, 12, 12, 16})
	})

	t.Run("1D_Pad_And_OutputPadding", func(t *testing.T) {
		// ConvTranspose: input=[1,2], kernel=[1,2,3], stride=2, pad=[1,1], output_padding=1
		// -> ConvGeneral: reversed kernel=[3,2,1], inputDilations=[2], paddings=[[1, 2]].
		b := backend.Builder("ct_1d_outpad")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 1, 1, 2), nil)
		if err != nil {
			t.Fatal(err)
		}
		w, err := fn.Constant([]float32{3, 2, 1}, 1, 1, 3)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.ConvGeneral(x, w, axes1D, []int{1}, [][2]int{{1, 2}}, []int{2}, []int{1}, 1, 1)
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

		assertOpPresence(t, exec, true)

		inBuf, err := backend.BufferFromFlatData(0, []float32{1, 2}, shapes.Make(dtypes.Float32, 1, 1, 2))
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
		assertClose(t, got, []float32{2, 5, 4, 6})
	})

	t.Run("1D_OutputPadding_Exceeds_EffK", func(t *testing.T) {
		// ConvTranspose: input=[1,2], kernel=[1,2], stride=2, pad=[0,0], output_padding=1
		// -> effK=2, ConvGeneral paddings=[[1, 2]] -> ctPadAfter=0, output_padding=1.
		// Output: 1*[1,2] at 0 + 2*[1,2] at 2 + trailing 0 -> [1, 2, 2, 4, 0].
		b := backend.Builder("ct_1d_outpad_extra")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 1, 1, 2), nil)
		if err != nil {
			t.Fatal(err)
		}
		w, err := fn.Constant([]float32{2, 1}, 1, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.ConvGeneral(x, w, axes1D, []int{1}, [][2]int{{1, 2}}, []int{2}, []int{1}, 1, 1)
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

		assertOpPresence(t, exec, true)

		inBuf, err := backend.BufferFromFlatData(0, []float32{1, 2}, shapes.Make(dtypes.Float32, 1, 1, 2))
		if err != nil {
			t.Fatal(err)
		}
		defer inBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, 5)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		assertClose(t, got, []float32{1, 2, 2, 4, 0})
	})

	t.Run("1D_Grouped_InputDilation", func(t *testing.T) {
		// groups=2, C_in=2 (1 per group), C_out=2 (1 per group), K=2, stride=2.
		// group 0: input=[1, 2], ct_kernel=[1, 10] -> [1, 10, 2, 20]
		// group 1: input=[3, 4], ct_kernel=[2, 20] -> [6, 60, 8, 80]
		// ConvGeneral kernel OIHW [2, 1, 2] spatially reversed: [[10, 1], [20, 2]].
		b := backend.Builder("ct_1d_grouped")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 1, 2, 2), nil)
		if err != nil {
			t.Fatal(err)
		}
		w, err := fn.Constant([]float32{10, 1, 20, 2}, 2, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.ConvGeneral(x, w, axes1D, []int{1}, [][2]int{{1, 1}}, []int{2}, []int{1}, 2, 1)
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

		assertOpPresence(t, exec, true)

		inBuf, err := backend.BufferFromFlatData(0, []float32{1, 2, 3, 4}, shapes.Make(dtypes.Float32, 1, 2, 2))
		if err != nil {
			t.Fatal(err)
		}
		defer inBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, 8)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		assertClose(t, got, []float32{1, 10, 2, 20, 6, 60, 8, 80})
	})

	t.Run("1D_Fallback_StridesAndInputDilation", func(t *testing.T) {
		// strides=[2] combined with inputDilations=[2] cannot be represented as ConvTranspose
		// and must fall back to Pad + Conv.
		b := backend.Builder("ct_1d_fallback")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 1, 1, 2), nil)
		if err != nil {
			t.Fatal(err)
		}
		w, err := fn.Constant([]float32{1, 2, 3}, 1, 1, 3)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.ConvGeneral(x, w, axes1D, []int{2}, [][2]int{{2, 2}}, []int{2}, []int{1}, 1, 1)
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

		assertOpPresence(t, exec, false)

		inBuf, err := backend.BufferFromFlatData(0, []float32{1, 2}, shapes.Make(dtypes.Float32, 1, 1, 2))
		if err != nil {
			t.Fatal(err)
		}
		defer inBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		// Unstrided output is [3, 2, 7, 4, 2]; stride=2 takes indices 0, 2, 4 -> [3, 7, 2].
		got := make([]float32, 3)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		assertClose(t, got, []float32{3, 7, 2})
	})
}

// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxbackend

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestClampAsONNXClip(t *testing.T) {
	onBackend := backend.(*Backend)
	prevKeep := onBackend.KeepModelProto()
	onBackend.SetKeepModelProto(true)
	defer onBackend.SetKeepModelProto(prevKeep)

	assertClipOps := func(t *testing.T, exec compute.Executable, wantClip bool) {
		t.Helper()
		mp := exec.(onnxExecutable).ModelProto()
		if mp == nil {
			t.Fatal("ModelProto is nil")
		}
		var clipCount, minCount, maxCount int
		for _, n := range mp.GetGraph().GetNode() {
			switch n.GetOpType() {
			case "Clip":
				clipCount++
			case "Min":
				minCount++
			case "Max":
				maxCount++
			}
		}
		if wantClip {
			if clipCount != 1 || minCount != 0 || maxCount != 0 {
				t.Fatalf("expected 1 Clip and 0 Min/Max nodes, got Clip=%d Min=%d Max=%d", clipCount, minCount, maxCount)
			}
		} else {
			if clipCount != 0 || minCount != 1 || maxCount != 1 {
				t.Fatalf("expected 0 Clip and 1 Min/1 Max fallback nodes, got Clip=%d Min=%d Max=%d", clipCount, minCount, maxCount)
			}
		}
	}

	t.Run("ScalarBounds_AllDTypes", func(t *testing.T) {
		cases := []struct {
			name     string
			dtype    dtypes.DType
			wantClip bool
			min      any
			x        any
			max      any
			want     any
		}{
			{"Float32", dtypes.Float32, true, float32(0), []float32{-2, 0, 3.5, 6, 9}, float32(6), []float32{0, 0, 3.5, 6, 6}},
			{"Float64", dtypes.Float64, true, float64(-1), []float64{-5, 0, 2, 10}, float64(3), []float64{-1, 0, 2, 3}},
			{"Float16", dtypes.Float16, true, float16.FromFloat32(0), []float16.Float16{float16.FromFloat32(-2), float16.FromFloat32(3), float16.FromFloat32(8)}, float16.FromFloat32(6), []float16.Float16{float16.FromFloat32(0), float16.FromFloat32(3), float16.FromFloat32(6)}},
			{"BFloat16", dtypes.BFloat16, false, bfloat16.FromFloat32(0), []bfloat16.BFloat16{bfloat16.FromFloat32(-2), bfloat16.FromFloat32(3), bfloat16.FromFloat32(8)}, bfloat16.FromFloat32(6), []bfloat16.BFloat16{bfloat16.FromFloat32(0), bfloat16.FromFloat32(3), bfloat16.FromFloat32(6)}},
			{"Int8", dtypes.Int8, true, int8(-2), []int8{-128, -1, 0, 127}, int8(2), []int8{-2, -1, 0, 2}},
			{"Uint8", dtypes.Uint8, true, uint8(2), []uint8{0, 3, 255}, uint8(4), []uint8{2, 3, 4}},
			{"Int32", dtypes.Int32, true, int32(-10), []int32{-100, 0, 100}, int32(10), []int32{-10, 0, 10}},
			{"Uint32", dtypes.Uint32, true, uint32(5), []uint32{0, 10, 50}, uint32(20), []uint32{5, 10, 20}},
			{"Int64", dtypes.Int64, true, int64(-10), []int64{-100, 0, 100}, int64(10), []int64{-10, 0, 10}},
			{"Uint64", dtypes.Uint64, true, uint64(5), []uint64{0, 10, 50}, uint64(20), []uint64{5, 10, 20}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				testutil.SkipIfMissingDType(t, backend, tc.dtype)
				b := backend.Builder("clip_" + tc.name)
				fn := b.Main()
				pMin, err := fn.Parameter("min", shapes.Make(tc.dtype), nil)
				if err != nil {
					t.Fatal(err)
				}
				pX, err := fn.Parameter("x", shapes.MakeDynamic(tc.dtype, []int{shapes.DynamicDim}, []string{"n"}), nil)
				if err != nil {
					t.Fatal(err)
				}
				pMax, err := fn.Parameter("max", shapes.Make(tc.dtype), nil)
				if err != nil {
					t.Fatal(err)
				}
				y, err := fn.Clamp(pMin, pX, pMax)
				if err != nil {
					t.Fatal(err)
				}
				if err := fn.Return([]compute.Value{y}, nil); err != nil {
					t.Fatal(err)
				}
				exec, err := b.Compile()
				if compute.IsNotImplemented(err) {
					t.Skipf("Clamp(%s) not implemented by ORT provider: %v", tc.name, err)
				}
				if err != nil {
					t.Fatalf("Compile(%s) failed: %v", tc.name, err)
				}
				defer exec.Finalize()

				assertClipOps(t, exec, tc.wantClip)

				got, err := testutil.Exec1(backend, []any{tc.min, tc.x, tc.max},
					func(f compute.Function, params []compute.Value) (compute.Value, error) {
						return f.Clamp(params[0], params[1], params[2])
					})
				if err != nil {
					t.Fatalf("Clamp(%s) execution failed: %v", tc.name, err)
				}
				if ok, diff := testutil.IsEqual(tc.want, got); !ok {
					t.Errorf("Clamp(%s) mismatch:\n%s", tc.name, diff)
				}
			})
		}
	})

	t.Run("ElementwiseBounds_Fallback", func(t *testing.T) {
		b := backend.Builder("clamp_elementwise")
		fn := b.Main()
		pMin, err := fn.Parameter("min", shapes.Make(dtypes.Float32, 3), nil)
		if err != nil {
			t.Fatal(err)
		}
		pX, err := fn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)
		if err != nil {
			t.Fatal(err)
		}
		pMax, err := fn.Parameter("max", shapes.Make(dtypes.Float32, 3), nil)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.Clamp(pMin, pX, pMax)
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

		assertClipOps(t, exec, false)
	})
}

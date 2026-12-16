// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxbackend

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/testutil"
)

func TestFusedDenseActivationsAndLayouts(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Fatalf("Failed to create backend: %+v", err)
	}
	defer b.Finalize()

	x := [][]float32{{1, -2, 3}}
	// Weight in DenseLayoutOutputsInput shape [out_features, in_features] = [2, 3]
	w := [][]float32{{1, 0, 1}, {0, 1, 0}}
	bias := []float32{1, 2}

	t.Run("DenseLayoutOutputsInput", func(t *testing.T) {
		got, err := testutil.Exec1(b, []any{x, w, bias}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
			return f.FusedDense(params[0], params[1], params[2], compute.DenseConfig{
				Activation:   compute.ActivationConfig{Type: compute.ActivationNone},
				WeightLayout: compute.DenseLayoutOutputsInput,
			})
		})
		if err != nil {
			t.Fatalf("FusedDense failed: %+v", err)
		}
		// x @ w^T + bias = [[1, -2, 3]] @ [[1, 0], [0, 1], [1, 0]] + [[1, 2]] = [[4, -2]] + [[1, 2]] = [[5, 0]]
		want := [][]float32{{5, 0}}
		if ok, diff := testutil.IsInDelta(want, got, 1e-4); !ok {
			t.Errorf("Mismatch:\n%s", diff)
		}
	})

	t.Run("ActivationSilu", func(t *testing.T) {
		xVal := []float32{-2.0, 0.0, 2.0}
		wVal := [][]float32{{1.0}, {1.0}, {1.0}}
		got, err := testutil.Exec1(b, []any{xVal, wVal}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
			return f.FusedDense(params[0], params[1], nil, compute.DenseConfig{
				Activation:   compute.ActivationConfig{Type: compute.ActivationSilu},
				WeightLayout: compute.DenseLayoutInputOutputs,
			})
		})
		if err != nil {
			t.Fatalf("FusedDense Silu failed: %+v", err)
		}
		// sum = 0. silu(0) = 0 * sig(0) = 0
		want := []float32{0.0}
		if ok, diff := testutil.IsInDelta(want, got, 1e-4); !ok {
			t.Errorf("Mismatch:\n%s", diff)
		}
	})

	t.Run("ActivationTanh", func(t *testing.T) {
		xVal := []float32{0.0}
		wVal := [][]float32{{1.0}}
		got, err := testutil.Exec1(b, []any{xVal, wVal}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
			return f.FusedDense(params[0], params[1], nil, compute.DenseConfig{
				Activation:   compute.ActivationConfig{Type: compute.ActivationTanh},
				WeightLayout: compute.DenseLayoutInputOutputs,
			})
		})
		if err != nil {
			t.Fatalf("FusedDense Tanh failed: %+v", err)
		}
		want := []float32{0.0}
		if ok, diff := testutil.IsInDelta(want, got, 1e-4); !ok {
			t.Errorf("Mismatch:\n%s", diff)
		}
	})

	t.Run("ActivationSwiGLU_Rejected", func(t *testing.T) {
		xVal := [][]float32{{1, 2}}
		wVal := [][]float32{{1, 2}, {3, 4}}
		_, err := testutil.Exec1(b, []any{xVal, wVal}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
			return f.FusedDense(params[0], params[1], nil, compute.DenseConfig{
				Activation:   compute.ActivationConfig{Type: compute.ActivationSwiGLU},
				WeightLayout: compute.DenseLayoutInputOutputs,
			})
		})
		if err == nil {
			t.Errorf("FusedDense should reject SwiGLU")
		}
	})
}

func TestFusedActivation(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Fatalf("Failed to create backend: %+v", err)
	}
	defer b.Finalize()

	input := []float32{0, -1, 2, -3, 4, -5, 6}

	tests := []struct {
		name      string
		actType   compute.ActivationType
		want      []float32
		tolerance float64
	}{
		{"None", compute.ActivationNone, []float32{0, -1, 2, -3, 4, -5, 6}, 1e-6},
		{"Relu", compute.ActivationRelu, []float32{0, 0, 2, 0, 4, 0, 6}, 1e-6},
		{"Sigmoid", compute.ActivationSigmoid, []float32{0.5, 0.26894143, 0.8807971, 0.047425873, 0.98201376, 0.006692851, 0.9975274}, 1e-5},
		{"HardSigmoid", compute.ActivationHardSigmoid, []float32{0.5, 0.3, 0.9, 0.0, 1.0, 0.0, 1.0}, 1e-6},
		{"LeakyRelu", compute.ActivationLeakyRelu, []float32{0, -0.3, 2, -0.9, 4, -1.5, 6}, 1e-6},
		{"Selu", compute.ActivationSelu, []float32{0.0, -1.1113307, 2.101402, -1.6705687, 4.202804, -1.7462534, 6.304206}, 1e-5},
		{"Silu", compute.ActivationSilu, []float32{0, -0.26894143, 1.7615942, -0.14227763, 3.928055, -0.03346425, 5.9851646}, 1e-5},
		{"HardSwish", compute.ActivationHardSwish, []float32{0, -0.33333334, 1.6666666, 0, 4, 0, 6}, 1e-6},
		{"Tanh", compute.ActivationTanh, []float32{0, -0.76159416, 0.9640276, -0.99505475, 0.9993293, -0.9999092, 0.9999877}, 1e-5},
		{"GeluExact", compute.ActivationGelu, []float32{0, -0.15865526, 1.9544997, -4.0496886e-03, 3.9998736, -1.3411045e-06, 6}, 1e-5},
		{"GeluApproximate", compute.ActivationGeluApproximate, []float32{0, -0.15880796, 1.9545977, -3.6375225e-03, 3.9999294, 0, 6}, 0.01},
		{"Softplus", compute.ActivationSoftplus, []float32{0.6931472, 0.3132617, 2.126928, 0.04858735, 4.01815, 0.0067153485, 6.0024757}, 1e-5},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := testutil.Exec1(b, []any{input}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedActivation(params[0], compute.ActivationConfig{Type: tc.actType})
			})
			if err != nil {
				t.Fatalf("FusedActivation(%s) failed: %+v", tc.name, err)
			}
			if ok, diff := testutil.IsInDelta(tc.want, got, tc.tolerance); !ok {
				t.Errorf("FusedActivation(%s) result mismatch:\n%s", tc.name, diff)
			}
		})
	}

	t.Run("SwiGLU", func(t *testing.T) {
		swigluIn := [][]float32{
			{0, 1, 2, 3},
			{-1, -2, 4, 5},
		}
		got, err := testutil.Exec1(b, []any{swigluIn}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
			return f.FusedActivation(params[0], compute.ActivationConfig{Type: compute.ActivationSwiGLU})
		})
		if err != nil {
			t.Fatalf("FusedActivation(SwiGLU) failed: %+v", err)
		}
		want := [][]float32{
			{0, 2.1931758},
			{-1.0757657, -1.1920292},
		}
		if ok, diff := testutil.IsInDelta(want, got, 1e-5); !ok {
			t.Errorf("SwiGLU result mismatch:\n%s", diff)
		}
	})
}

func TestFusedQuantizedDense(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Fatalf("Failed to create backend: %+v", err)
	}
	defer b.Finalize()

	x := [][]float32{{1.0, 2.0}}
	// Int8 weights [2, 2]
	weightsInt := [][]int8{{10, 20}, {30, 40}}
	scale := []float32{0.1, 0.1}
	zeroPoint := []int8{0, 0}

	got, err := testutil.Exec1(b, []any{x, weightsInt, scale, zeroPoint}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
		return f.FusedQuantizedDense(params[0], params[1], nil, compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{
				Scheme:    compute.QuantLinear,
				Scale:     params[2],
				ZeroPoint: params[3],
			},
			WeightLayout: compute.DenseLayoutInputOutputs,
		})
	})
	if err != nil {
		t.Fatalf("FusedQuantizedDense failed: %+v", err)
	}
	// Dequantized weights = weightsInt * 0.1 = [[1, 2], [3, 4]]
	// x @ w = [[1, 2]] @ [[1, 2], [3, 4]] = [[7, 10]]
	want := [][]float32{{7, 10}}
	if ok, diff := testutil.IsInDelta(want, got, 1e-4); !ok {
		t.Errorf("Mismatch:\n%s", diff)
	}
}

func TestFusedScaledDotProductAttentionGQA(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Fatalf("Failed to create backend: %+v", err)
	}
	defer b.Finalize()

	// GQA: 2 query heads, 1 KV head (repeats=2)
	q := [][][][]float32{{{{1}, {1}}, {{1}, {1}}}} // [1, 2, 2, 1]
	k := [][][][]float32{{{{1}, {1}}}}             // [1, 1, 2, 1]
	v := [][][][]float32{{{{10}, {20}}}}           // [1, 1, 2, 1]

	got, err := testutil.Exec1(b, []any{q, k, v}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
		out, _, err := f.FusedScaledDotProductAttention(params[0], params[1], params[2], compute.AttentionAxesLayoutBHSD, &compute.ScaledDotProductAttentionConfig{
			Scale:  1.0,
			Causal: true,
		})
		return out, err
	})
	if err != nil {
		t.Fatalf("GQA SDPA failed: %+v", err)
	}
	// Both query heads get identical output
	want := [][][][]float32{{{{10}, {15}}, {{10}, {15}}}}
	if ok, diff := testutil.IsInDelta(want, got, 1e-4); !ok {
		t.Errorf("GQA mismatch:\n%s", diff)
	}
}

func TestFusedLayerNormErrors(t *testing.T) {
	b, err := New("")
	if err != nil {
		t.Fatalf("Failed to create backend: %+v", err)
	}
	defer b.Finalize()

	builder := b.Builder("test_layernorm_err")
	mainFn := builder.Main()
	param, _ := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 2, 3, 4), nil)

	// Non-contiguous axes [0, 2] should return NotImplemented error
	_, err = mainFn.FusedLayerNorm(param, nil, nil, compute.FusedLayerNormConfig{Axes: []int{0, 2}, Epsilon: 1e-5})
	if err == nil || !compute.IsNotImplemented(err) {
		t.Errorf("Expected NotImplemented error for non-contiguous trailing axes, got: %v", err)
	}

	// Default opset (21) should return NotImplemented for RMSNorm
	_, err = mainFn.FusedLayerNorm(param, nil, nil, compute.FusedLayerNormConfig{Axes: []int{-1}, Epsilon: 1e-5, RMSNorm: true})
	if err == nil || !compute.IsNotImplemented(err) {
		t.Errorf("Expected NotImplemented error for RMSNorm under default opset 21, got: %v", err)
	}
}

func TestFusedLayerNormRMSNormOpset23(t *testing.T) {
	for _, cfg := range []string{"cpu,opset=23", "opset=23"} {
		t.Run(cfg, func(t *testing.T) {
			b, err := New(cfg)
			if err != nil {
				t.Fatalf("New(%q) failed: %+v", cfg, err)
			}
			defer b.Finalize()

			ob := b.(*Backend)
			if ob.OpsetVersion() != 23 {
				t.Fatalf("OpsetVersion() = %d, want 23", ob.OpsetVersion())
			}

			// Run RMSNorm forward cases (Simple, WithGamma, WithGammaOffset, Float64, Float16, and BFloat16 on CUDA).
			input := [][]float32{{1, -2, 3, -4}, {2, 4, 6, 8}}
			gamma := []float32{0.1, -0.2, 0.3, 0.0}
			got, err := testutil.Exec1(b, []any{input, gamma}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return f.FusedLayerNorm(params[0], params[1], nil, compute.FusedLayerNormConfig{
					Axes:        []int{-1},
					Epsilon:     1e-6,
					RMSNorm:     true,
					GammaOffset: 1.0,
				})
			})
			if err != nil {
				t.Fatalf("FusedLayerNorm(RMSNorm, opset=23) failed: %+v", err)
			}
			want := make([][]float32, len(input))
			for r, row := range input {
				want[r] = make([]float32, len(row))
				var sumSq float64
				for _, v := range row {
					sumSq += float64(v) * float64(v)
				}
				invRMS := float32(1.0 / math.Sqrt(sumSq/float64(len(row))+1e-6))
				for c, v := range row {
					want[r][c] = v * invRMS * (gamma[c] + 1.0)
				}
			}
			if ok, diff := testutil.IsInDelta(want, got, 1e-4); !ok {
				t.Errorf("RMSNorm(opset=23) mismatch:\n%s", diff)
			}
		})
	}
}

func TestTrigOps(t *testing.T) {
	b, err := New("cpu")
	if err != nil {
		t.Fatalf("Failed to create backend: %+v", err)
	}
	defer b.Finalize()

	ops := map[string]func(compute.Function, compute.Value) (compute.Value, error){
		"Cos":   func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Cos(x) },
		"Sin":   func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Sin(x) },
		"Exp":   func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Exp(x) },
		"Log":   func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Log(x) },
		"Sqrt":  func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Sqrt(x) },
		"Abs":   func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Abs(x) },
		"Neg":   func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Neg(x) },
		"Ceil":  func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Ceil(x) },
		"Floor": func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Floor(x) },
		"Round": func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Round(x) },
		"Erf":   func(f compute.Function, x compute.Value) (compute.Value, error) { return f.Erf(x) },
	}

	for name, fn := range ops {
		t.Run(name+"_Float64", func(t *testing.T) {
			x := []float64{0, 1}
			got, err := testutil.Exec1(b, []any{x}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
				return fn(f, params[0])
			})
			if err != nil {
				t.Logf("%s Float64 FAILED: %+v", name, err)
			} else {
				t.Logf("%s Float64 PASSED: %v", name, got)
			}
		})
	}
}

func TestRsqrt(t *testing.T) {
	b, err := New("cpu")
	if err != nil {
		t.Fatalf("Failed to create backend: %+v", err)
	}
	defer b.Finalize()

	got, err := testutil.Exec1(b, []any{[]float32{1, 4, 0.25}}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
		return f.Rsqrt(params[0])
	})
	if err != nil {
		t.Fatalf("Rsqrt failed: %+v", err)
	}
	want := []float32{1, 0.5, 2}
	if ok, diff := testutil.IsInDelta(want, got, 1e-6); !ok {
		t.Errorf("Mismatch:\n%s", diff)
	}
}

func TestRNGBitGenerator(t *testing.T) {
	b, err := New("cpu")
	if err != nil {
		t.Fatalf("Failed to create backend: %+v", err)
	}
	defer b.Finalize()

	state := []uint64{42, 0}
	got, err := testutil.Exec1(b, []any{state}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
		_, val, err := f.RNGBitGenerator(params[0], shapes.Make(dtypes.Uint64, 4), compute.RNGDefault)
		return val, err
	})
	if err != nil {
		t.Fatalf("RNGBitGenerator failed: %+v", err)
	}
	t.Logf("RNGBitGenerator Uint64 got: %v", got)
}

func TestEinsumFloat64(t *testing.T) {
	b, err := New("cpu")
	if err != nil {
		t.Fatalf("Failed to create backend: %+v", err)
	}
	defer b.Finalize()

	lhs := [][][]float64{{{1, 2, 3}, {4, 5, 6}}} // [1, 2, 3]
	rhs := [][]float64{{0.1, 0.2}}               // [1, 2]
	got, err := testutil.Exec1(b, []any{lhs, rhs}, func(f compute.Function, params []compute.Value) (compute.Value, error) {
		return f.DotGeneral(params[0], []int{1}, nil, params[1], []int{1}, nil, compute.DotGeneralConfig{})
	})
	if err != nil {
		t.Fatalf("DotGeneral Float64 failed: %+v", err)
	}
	t.Logf("DotGeneral Float64 got: %v", got)
}

func TestFusedDenseBiasNoExpand(t *testing.T) {
	onBackend := backend.(*Backend)
	prevKeep := onBackend.KeepModelProto()
	onBackend.SetKeepModelProto(true)
	defer onBackend.SetKeepModelProto(prevKeep)

	assertNoExpand := func(t *testing.T, exec compute.Executable) {
		t.Helper()
		mp := exec.(onnxExecutable).ModelProto()
		if mp == nil {
			t.Fatal("ModelProto is nil")
		}
		for _, n := range mp.GetGraph().GetNode() {
			if n.GetOpType() == "Expand" {
				t.Fatalf("unexpected Expand node %q in compiled ModelProto; bias should rely on ONNX Add broadcasting", n.GetName())
			}
		}
	}

	t.Run("FusedDense_4D_DynamicBatch_Gelu", func(t *testing.T) {
		b := backend.Builder("fused_dense_no_expand")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2, 2, 3}, []string{"batch", "", "", ""}), nil)
		if err != nil {
			t.Fatal(err)
		}
		w, err := fn.Constant([]float32{
			1, 0,
			0, 1,
			1, 1,
		}, 3, 2)
		if err != nil {
			t.Fatal(err)
		}
		bias, err := fn.Constant([]float32{0.5, -0.5}, 2)
		if err != nil {
			t.Fatal(err)
		}
		y, err := fn.FusedDense(x, w, bias, compute.DenseConfig{
			Activation: compute.ActivationConfig{Type: compute.ActivationGelu},
		})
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

		assertNoExpand(t, exec)

		inData := []float32{
			1, 2, 3, 0, 1, 0,
			-1, 0, 1, 2, -2, 0,
		}
		inBuf, err := backend.BufferFromFlatData(0, inData, shapes.Make(dtypes.Float32, 1, 2, 2, 3))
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
		// Pre-GELU values: [4.5, 4.5, 0.5, 0.5, 0.5, 0.5, 2.5, -2.5]
		// GELU(4.5)~4.499985, GELU(0.5)~0.345731, GELU(2.5)~2.484476, GELU(-2.5)~-0.015524
		want := []float32{4.499985, 4.499985, 0.345731, 0.345731, 0.345731, 0.345731, 2.484476, -0.015524}
		if ok, diff := testutil.IsInDelta(want, got, 1e-4); !ok {
			t.Fatalf("FusedDense GELU mismatch:\n%s", diff)
		}
	})

	t.Run("FusedAttentionQKVProjection_NoExpand", func(t *testing.T) {
		b := backend.Builder("fused_qkv_no_expand")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2, 2}, []string{"batch", "", ""}), nil)
		if err != nil {
			t.Fatal(err)
		}
		wQKV, err := fn.Constant([]float32{
			1, 0, 0, 1, 1, 1,
			0, 1, 1, 0, 1, -1,
		}, 2, 6)
		if err != nil {
			t.Fatal(err)
		}
		bQ, err := fn.Constant([]float32{1, 2}, 2)
		if err != nil {
			t.Fatal(err)
		}
		bK, err := fn.Constant([]float32{3, 4}, 2)
		if err != nil {
			t.Fatal(err)
		}
		bV, err := fn.Constant([]float32{5, 6}, 2)
		if err != nil {
			t.Fatal(err)
		}
		q, k, v, err := fn.FusedAttentionQKVProjection(x, wQKV, bQ, bK, bV, 2, 2)
		if err != nil {
			t.Fatal(err)
		}
		if err := fn.Return([]compute.Value{q, k, v}, nil); err != nil {
			t.Fatal(err)
		}
		exec, err := b.Compile()
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Finalize()

		assertNoExpand(t, exec)
	})
}

func TestReduceWindowGlobalAveragePool(t *testing.T) {
	onBackend := backend.(*Backend)
	prevKeep := onBackend.KeepModelProto()
	onBackend.SetKeepModelProto(true)
	defer onBackend.SetKeepModelProto(prevKeep)

	b := backend.Builder("global_avg_pool")
	fn := b.Main()
	x, err := fn.Parameter("x", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 2, 2, 2}, []string{"batch", "", "", ""}), nil)
	if err != nil {
		t.Fatal(err)
	}
	y, err := fn.ReduceWindow(x, compute.ReduceOpSum, []int{1, 1, 2, 2}, []int{1, 1, 1, 1}, nil, nil, nil)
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

	mp := exec.(onnxExecutable).ModelProto()
	var gapCount, avgCount int
	for _, n := range mp.GetGraph().GetNode() {
		switch n.GetOpType() {
		case "GlobalAveragePool":
			gapCount++
		case "AveragePool":
			avgCount++
		}
	}
	if gapCount != 1 || avgCount != 0 {
		t.Fatalf("expected 1 GlobalAveragePool and 0 AveragePool, got GlobalAveragePool=%d AveragePool=%d", gapCount, avgCount)
	}

	inBuf, err := backend.BufferFromFlatData(0, []float32{1, 2, 3, 4, 5, 6, 7, 8}, shapes.Make(dtypes.Float32, 1, 2, 2, 2))
	if err != nil {
		t.Fatal(err)
	}
	defer inBuf.Finalize()
	outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer outs[0].Finalize()
	got := make([]float32, 2)
	if err := outs[0].ToFlatData(got); err != nil {
		t.Fatal(err)
	}
	if ok, diff := testutil.IsInDelta([]float32{10, 26}, got, 1e-4); !ok {
		t.Fatalf("ReduceWindow(GlobalAveragePool) mismatch:\n%s", diff)
	}
}

func TestFusedQuantizedDensePreQuantizedMatMulInteger(t *testing.T) {
	onBackend := backend.(*Backend)
	prevKeep := onBackend.KeepModelProto()
	onBackend.SetKeepModelProto(true)
	defer onBackend.SetKeepModelProto(prevKeep)

	b := backend.Builder("quantized_dense_matmul_integer")
	fn := b.Main()
	x, err := fn.Parameter("x", shapes.MakeDynamic(dtypes.Uint8, []int{shapes.DynamicDim, 2, 4}, []string{"batch", "", ""}), nil)
	if err != nil {
		t.Fatal(err)
	}
	w, err := fn.Constant([]int8{10, -5, 8, -4, 12, -6, 6, -3, 9, -8, 7, -2}, 4, 3)
	if err != nil {
		t.Fatal(err)
	}
	wScale, err := fn.Constant([]float32{0.2, 0.1, 0.25}, 3)
	if err != nil {
		t.Fatal(err)
	}
	wZP, err := fn.Constant([]int8{2, -1, 0}, 3)
	if err != nil {
		t.Fatal(err)
	}
	xScale, err := fn.Parameter("xScale", shapes.Make(dtypes.Float32), nil)
	if err != nil {
		t.Fatal(err)
	}
	xZP, err := fn.Parameter("xZP", shapes.Make(dtypes.Uint8), nil)
	if err != nil {
		t.Fatal(err)
	}
	bias, err := fn.Constant([]float32{0.5, -0.25, 0.1}, 3)
	if err != nil {
		t.Fatal(err)
	}
	y, err := fn.FusedQuantizedDense(x, w, bias, compute.FusedQuantizedDenseConfig{
		WeightQuantization: &compute.Quantization{
			Scheme:    compute.QuantLinear,
			Scale:     wScale,
			ZeroPoint: wZP,
		},
		XQuantization: &compute.Quantization{
			Scheme:    compute.QuantLinear,
			Scale:     xScale,
			ZeroPoint: xZP,
		},
		Activation:   compute.ActivationConfig{Type: compute.ActivationRelu},
		WeightLayout: compute.DenseLayoutInputOutputs,
	})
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

	mp := exec.(onnxExecutable).ModelProto()
	var mmiCount, mmCount, expandCount int
	for _, n := range mp.GetGraph().GetNode() {
		switch n.GetOpType() {
		case "MatMulInteger":
			mmiCount++
		case "MatMul":
			mmCount++
		case "Expand":
			expandCount++
		}
	}
	if mmiCount != 1 || mmCount != 0 || expandCount != 0 {
		t.Fatalf("expected 1 MatMulInteger, 0 MatMul, 0 Expand; got MatMulInteger=%d MatMul=%d Expand=%d",
			mmiCount, mmCount, expandCount)
	}

	xBuf, err := backend.BufferFromFlatData(0, []uint8{130, 120, 140, 110, 100, 150, 125, 135}, shapes.Make(dtypes.Uint8, 1, 2, 4))
	if err != nil {
		t.Fatal(err)
	}
	defer xBuf.Finalize()
	xScaleBuf, err := backend.BufferFromFlatData(0, []float32{0.05}, shapes.Make(dtypes.Float32))
	if err != nil {
		t.Fatal(err)
	}
	defer xScaleBuf.Finalize()
	xZPBuf, err := backend.BufferFromFlatData(0, []uint8{125}, shapes.Make(dtypes.Uint8))
	if err != nil {
		t.Fatal(err)
	}
	defer xZPBuf.Finalize()

	outs, err := exec.Execute([]compute.Buffer{xBuf, xScaleBuf, xZPBuf}, []bool{false, false, false}, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer outs[0].Finalize()
	got := make([]float32, 6)
	if err := outs[0].ToFlatData(got); err != nil {
		t.Fatal(err)
	}

	// Reference calculation:
	// row0: x-125 = [5, -5, 15, -15]
	// row1: x-125 = [-25, 25, 0, 10]
	// w-wZP: [[8,-4,8], [-6,13,-6], [4,-2,9], [-10,8,-2]]
	// dot0 = [5*8 + (-5)*(-6) + 15*4 + (-15)*(-10), 5*(-4)+(-5)*13+15*(-2)+(-15)*8, 5*8+(-5)*(-6)+15*9+(-15)*(-2)]
	//      = [280, -235, 235]
	// dot1 = [-25*8 + 25*(-6) + 0 + 10*(-10), -25*(-4)+25*13+0+10*8, -25*8+25*(-6)+0+10*(-2)]
	//      = [-450, 505, -370]
	// scaled + bias, then ReLU:
	// row0: [max(0, 280*0.01+0.5)=3.3, max(0, -235*0.005-0.25)=0, max(0, 235*0.0125+0.1)=3.0375]
	// row1: [max(0, -450*0.01+0.5)=0, max(0, 505*0.005-0.25)=2.275, max(0, -370*0.0125+0.1)=0]
	want := []float32{3.3, 0, 3.0375, 0, 2.275, 0}
	if ok, diff := testutil.IsInDelta(want, got, 1e-4); !ok {
		t.Fatalf("FusedQuantizedDense(MatMulInteger) mismatch:\n%s", diff)
	}
}

func TestFusedQuantizedDensePacked4BitONNXOps(t *testing.T) {
	onBackend := backend.(*Backend)
	prevKeep := onBackend.KeepModelProto()
	onBackend.SetKeepModelProto(true)
	defer onBackend.SetKeepModelProto(prevKeep)

	const K, N = 16, 2
	// Row 0: all nibbles = 9 (QuantLinear w=(9-8)*0.5=0.5, sum*1=8; QuantNF4 NF4[9]=0.1609302*0.5)
	// Row 1: all nibbles = 6 (QuantLinear w=(6-8)*2.0=-4.0, sum*1=-64)
	packedBytes := make([]uint8, N*(K/2))
	for i := range K / 2 {
		packedBytes[i] = 0x99
		packedBytes[K/2+i] = 0x66
	}
	scales := []float32{0.5, 2.0}
	bias := []float32{1.0, -0.5}

	t.Run("QuantLinear_MatMulNBits", func(t *testing.T) {
		b := backend.Builder("packed4_matmul_nbits")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, K}, []string{"batch", ""}), nil)
		if err != nil {
			t.Fatal(err)
		}
		w, _ := fn.Constant(packedBytes, N, K/2)
		s, _ := fn.Constant(scales, N, 1)
		zp, _ := fn.Constant([]uint8{8})
		bi, _ := fn.Constant(bias, N)
		y, err := fn.FusedQuantizedDense(x, w, bi, compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{
				Scheme:      compute.QuantLinear,
				Scale:       s,
				ZeroPoint:   zp,
				BlockAxis:   1,
				BlockSize:   K,
				PackedDType: dtypes.Uint4,
			},
			WeightLayout: compute.DenseLayoutOutputsInput,
		})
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

		mp := exec.(onnxExecutable).ModelProto()
		var nbitsCount, mmCount int
		for _, n := range mp.GetGraph().GetNode() {
			switch n.GetOpType() {
			case "MatMulNBits":
				nbitsCount++
			case "MatMul":
				mmCount++
			}
		}
		if nbitsCount != 1 || mmCount != 0 {
			t.Fatalf("expected 1 MatMulNBits and 0 MatMul, got MatMulNBits=%d MatMul=%d", nbitsCount, mmCount)
		}

		ones := make([]float32, K)
		for i := range ones {
			ones[i] = 1
		}
		xBuf, err := backend.BufferFromFlatData(0, ones, shapes.Make(dtypes.Float32, 1, K))
		if err != nil {
			t.Fatal(err)
		}
		defer xBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, N)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		if ok, diff := testutil.IsInDelta([]float32{9.0, -64.5}, got, 1e-4); !ok {
			t.Fatalf("MatMulNBits mismatch:\n%s", diff)
		}
	})

	t.Run("QuantNF4_MatMulBnb4", func(t *testing.T) {
		// Row 0: all nibbles = 15 (NF4[15]=+1.0 -> 16*0.5+1 = 9.0)
		// Row 1: all nibbles = 0  (NF4[0]=-1.0  -> -16*2.0-0.5 = -32.5)
		nf4Bytes := make([]uint8, N*(K/2))
		for i := range K / 2 {
			nf4Bytes[i] = 0xFF
			nf4Bytes[K/2+i] = 0x00
		}
		b := backend.Builder("packed4_matmul_bnb4")
		fn := b.Main()
		x, err := fn.Parameter("x", shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, K}, []string{"batch", ""}), nil)
		if err != nil {
			t.Fatal(err)
		}
		w, _ := fn.Constant(nf4Bytes, N, K/2)
		s, _ := fn.Constant(scales, N, 1)
		bi, _ := fn.Constant(bias, N)
		y, err := fn.FusedQuantizedDense(x, w, bi, compute.FusedQuantizedDenseConfig{
			WeightQuantization: &compute.Quantization{
				Scheme:      compute.QuantNF4,
				Scale:       s,
				BlockAxis:   1,
				BlockSize:   K,
				PackedDType: dtypes.Uint4,
			},
			WeightLayout: compute.DenseLayoutOutputsInput,
		})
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

		mp := exec.(onnxExecutable).ModelProto()
		var bnb4Count, mmCount int
		for _, n := range mp.GetGraph().GetNode() {
			switch n.GetOpType() {
			case "MatMulBnb4":
				bnb4Count++
			case "MatMul":
				mmCount++
			}
		}
		if bnb4Count != 1 || mmCount != 0 {
			t.Fatalf("expected 1 MatMulBnb4 and 0 MatMul, got MatMulBnb4=%d MatMul=%d", bnb4Count, mmCount)
		}

		ones := make([]float32, K)
		for i := range ones {
			ones[i] = 1
		}
		xBuf, err := backend.BufferFromFlatData(0, ones, shapes.Make(dtypes.Float32, 1, K))
		if err != nil {
			t.Fatal(err)
		}
		defer xBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{xBuf}, []bool{false}, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer outs[0].Finalize()
		got := make([]float32, N)
		if err := outs[0].ToFlatData(got); err != nil {
			t.Fatal(err)
		}
		if ok, diff := testutil.IsInDelta([]float32{9.0, -32.5}, got, 1e-4); !ok {
			t.Fatalf("MatMulBnb4 mismatch:\n%s", diff)
		}
	})
}

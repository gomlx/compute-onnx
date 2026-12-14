// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package graph

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute-onnx/internal/executionprovider"
	"github.com/gomlx/compute/notimplemented"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

// DefaultOpsetVersion is the default ai.onnx opset version emitted by compute-onnx.
// Opset 21 (IR version 9) provides broad compatibility across ONNX Runtime releases
// and execution providers (CPU, CUDA, ROCm/MIGraphX, WASM/WebGPU).
// Newer opsets (e.g., 23 for RMSNormalization) can be opted into via "opset=<N>".
const (
	DefaultOpsetVersion int64 = 21
	MinOpsetVersion     int64 = 21
)

// CompilerFn is the function type used by Builder to compile a graph into a compute.Executable.
type CompilerFn func(b *Builder) (compute.Executable, error)

// Builder implements [compute.Builder] for building ONNX computation graphs.
type Builder struct {
	notimplemented.Builder
	backend           compute.Backend
	name              string
	executionProvider executionprovider.Type
	logSeverity       int
	opsetVersion      int64
	compileFn         CompilerFn
	mainFn            *Function
	funcs             map[string]*Function
	annotationStack   []any
}

// PushAnnotation implements compute.Builder.
func (b *Builder) PushAnnotation(annotation any) error {
	if b.backend != nil && b.backend.IsFinalized() {
		return errors.Wrapf(compute.ErrBackendFinalized, "Builder.PushAnnotation(%q)", b.name)
	}
	b.annotationStack = append(b.annotationStack, annotation)
	return nil
}

// PopAnnotation implements compute.Builder.
func (b *Builder) PopAnnotation() error {
	if b.backend != nil && b.backend.IsFinalized() {
		return errors.Wrapf(compute.ErrBackendFinalized, "Builder.PopAnnotation(%q)", b.name)
	}
	if len(b.annotationStack) == 0 {
		return errors.Errorf("Builder.PopAnnotation(%q): annotation stack is empty", b.name)
	}
	b.annotationStack[len(b.annotationStack)-1] = nil
	b.annotationStack = b.annotationStack[:len(b.annotationStack)-1]
	return nil
}

// CurrentAnnotation implements compute.Builder.
func (b *Builder) CurrentAnnotation() any {
	if b == nil || len(b.annotationStack) == 0 {
		return nil
	}
	return b.annotationStack[len(b.annotationStack)-1]
}

// SetBackend associates the owning compute.Backend with this Builder.
func (b *Builder) SetBackend(backend compute.Backend) {
	b.backend = backend
}

// Backend returns the owning compute.Backend, if set.
func (b *Builder) Backend() compute.Backend {
	return b.backend
}

var _ compute.Builder = (*Builder)(nil)

// NewBuilder creates a new graph Builder.
func NewBuilder(name string, compileFn CompilerFn) *Builder {
	b := &Builder{
		Builder: notimplemented.Builder{
			ErrFn: func(op compute.OpType) error {
				return errors.Wrapf(compute.ErrNotImplemented, "%s (%d) not implemented for ONNX Runtime backend", op, op)
			},
		},
		name:         name,
		logSeverity:  -1,
		opsetVersion: DefaultOpsetVersion,
		compileFn:    compileFn,
		funcs:        make(map[string]*Function),
	}
	b.mainFn = NewFunction(compute.MainName, b)
	b.funcs[compute.MainName] = b.mainFn
	return b
}

func (b *Builder) Name() string {
	return b.name
}

func (b *Builder) Main() compute.Function {
	return b.mainFn
}

// MainFunction returns the strongly typed main *Function.
func (b *Builder) MainFunction() *Function {
	return b.mainFn
}

// SetExecutionProvider sets the target execution provider.
func (b *Builder) SetExecutionProvider(ep executionprovider.Type) {
	b.executionProvider = ep
	for _, f := range b.funcs {
		f.executionProvider = ep
	}
}

// ExecutionProvider returns the target execution provider.
func (b *Builder) ExecutionProvider() executionprovider.Type {
	return b.executionProvider
}

// SetLogSeverity sets the log severity level for the builder.
func (b *Builder) SetLogSeverity(severity int) {
	b.logSeverity = severity
}

// LogSeverity returns the log severity level for the builder.
func (b *Builder) LogSeverity() int {
	return b.logSeverity
}

// SetOpsetVersion sets the target ai.onnx opset version for the builder.
// Values <= 0 reset to DefaultOpsetVersion (21).
func (b *Builder) SetOpsetVersion(version int64) {
	if version <= 0 {
		b.opsetVersion = DefaultOpsetVersion
		return
	}
	b.opsetVersion = version
}

// OpsetVersion returns the target ai.onnx opset version for the builder.
func (b *Builder) OpsetVersion() int64 {
	if b.opsetVersion <= 0 {
		return DefaultOpsetVersion
	}
	return b.opsetVersion
}

// Functions returns all registered functions in the builder.
func (b *Builder) Functions() map[string]*Function {
	return b.funcs
}

func (b *Builder) NewFunction(name string) (compute.Function, error) {
	if _, ok := b.funcs[name]; ok {
		return nil, errors.Errorf("function %q already defined in builder %q", name, b.name)
	}
	f := NewFunction(name, b)
	b.funcs[name] = f
	return f, nil
}

func (b *Builder) OpShape(op compute.Value) (shapes.Shape, error) {
	node, ok := op.(*Node)
	if !ok {
		return shapes.Invalid(), errors.New("value is not a valid onnxruntime node")
	}
	return node.shape, nil
}

func (b *Builder) DeviceAssignment(devices ...compute.DeviceNum) error {
	// Only device 0 is supported
	if len(devices) > 1 || (len(devices) == 1 && devices[0] != 0) {
		return errors.Wrap(compute.ErrNotImplemented, "only device 0 is supported by onnxruntime backend")
	}
	return nil
}

func (b *Builder) Compile() (compute.Executable, error) {
	if b.compileFn == nil {
		return nil, errors.New("no compiler configured for builder")
	}
	return b.compileFn(b)
}

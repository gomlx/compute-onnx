// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxbackend

import (
	"time"

	"github.com/gomlx/compute"
	onnx "github.com/gomlx/compute-onnx/support/protos"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

var _ profile.BackendProfiler = (*Backend)(nil)

// AttachProfiler implements profile.BackendProfiler.
func (b *Backend) AttachProfiler(session *profile.Session) error {
	if b.IsFinalized() {
		return errors.Wrapf(compute.ErrBackendFinalized, "backend %q: AttachProfiler", BackendName)
	}
	if !b.profileSession.CompareAndSwap(nil, session) {
		return errors.Errorf("backend %q: AttachProfiler: another profiling session is already attached", BackendName)
	}
	return nil
}

// DetachProfiler implements profile.BackendProfiler.
func (b *Backend) DetachProfiler(session *profile.Session) error {
	b.profileSession.CompareAndSwap(session, nil)
	return nil
}

// HasAnnotatedExecutables implements profile.BackendProfiler.
func (b *Backend) HasAnnotatedExecutables() (hasCompiled bool, hasAnnotations bool) {
	return b.compiledExecCount.Load() > 0, b.annotatedExecCount.Load() > 0
}

// profiledExecutable wraps a compiled ONNX executable to record execution-level
// wall time, timeline spans, and Builder annotations when a profile.Session is attached.
type profiledExecutable struct {
	inner       compute.Executable
	backend     *Backend
	name        string
	annotations []profile.NodeAnnotation
	outShapes   []shapes.Shape
}

var _ compute.Executable = (*profiledExecutable)(nil)
var _ onnxExecutable = (*profiledExecutable)(nil)

func (e *profiledExecutable) Finalize() { e.inner.Finalize() }
func (e *profiledExecutable) Inputs() ([]string, []shapes.Shape) {
	return e.inner.Inputs()
}
func (e *profiledExecutable) Outputs() []shapes.Shape { return e.inner.Outputs() }

func (e *profiledExecutable) Backend() compute.Backend { return e.backend }
func (e *profiledExecutable) ModelProto() *onnx.ModelProto {
	if oe, ok := e.inner.(onnxExecutable); ok {
		return oe.ModelProto()
	}
	return nil
}

func (e *profiledExecutable) Execute(inputs []compute.Buffer, donate []bool, defaultDevice compute.DeviceNum) ([]compute.Buffer, error) {
	sess := e.backend.profileSession.Load()
	if sess == nil {
		return e.inner.Execute(inputs, donate, defaultDevice)
	}
	tok, recording := sess.BeginExecution(e.name)
	if !recording {
		return e.inner.Execute(inputs, donate, defaultDevice)
	}
	startNs := sess.NowNs()
	t0 := time.Now()
	outs, err := e.inner.Execute(inputs, donate, defaultDevice)
	durNs := time.Since(t0).Nanoseconds()
	if err == nil {
		var outBytes int64
		for _, s := range e.outShapes {
			if s.Ok() && !s.IsDynamic() {
				outBytes += s.ByteSize()
			}
		}
		meta := profile.NodeMeta{
			ExecName:           e.name,
			Label:              "ONNXRuntime.Run(" + e.name + ")",
			MultiOutputsShapes: e.outShapes,
			Annotations:        e.annotations,
		}
		sess.RecordAdHocOp(meta, durNs, durNs, outBytes, startNs, 1)
	}
	sess.EndExecution(tok, durNs, 0)
	return outs, err
}

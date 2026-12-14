// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package engine

import (
	"sync/atomic"
	"time"

	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
)

// ExecProfiler records execution-level wall time, timeline spans, and Builder
// annotations when a profile.Session is attached to the parent Backend.
type ExecProfiler struct {
	session     *atomic.Pointer[profile.Session]
	name        string
	annotations []profile.NodeAnnotation
	outShapes   []shapes.Shape
}

// NewExecProfiler creates an ExecProfiler tied to the backend's atomic profile session pointer.
func NewExecProfiler(session *atomic.Pointer[profile.Session], name string, annotations []profile.NodeAnnotation, outShapes []shapes.Shape) *ExecProfiler {
	return &ExecProfiler{
		session:     session,
		name:        name,
		annotations: annotations,
		outShapes:   outShapes,
	}
}

// Begin starts profiling an execution if a recording profile.Session is attached.
// When profiling is inactive, it performs a single atomic load and allocates nothing.
func (p *ExecProfiler) Begin() (sess *profile.Session, tok profile.ExecToken, startNs int64, t0 time.Time, active bool) {
	if p == nil || p.session == nil {
		return nil, profile.ExecToken{}, 0, time.Time{}, false
	}
	sess = p.session.Load()
	if sess == nil {
		return nil, profile.ExecToken{}, 0, time.Time{}, false
	}
	tok, recording := sess.BeginExecution(p.name)
	if !recording {
		return nil, profile.ExecToken{}, 0, time.Time{}, false
	}
	return sess, tok, sess.NowNs(), time.Now(), true
}

// End records the execution span and closes the profiling execution token.
func (p *ExecProfiler) End(sess *profile.Session, tok profile.ExecToken, startNs int64, t0 time.Time, err error) {
	durNs := time.Since(t0).Nanoseconds()
	if err == nil {
		var outBytes int64
		for _, s := range p.outShapes {
			if s.Ok() && !s.IsDynamic() {
				outBytes += s.ByteSize()
			}
		}
		meta := profile.NodeMeta{
			ExecName:           p.name,
			Label:              "ONNXRuntime.Run(" + p.name + ")",
			MultiOutputsShapes: p.outShapes,
			Annotations:        p.annotations,
		}
		sess.RecordAdHocOp(meta, durNs, durNs, outBytes, startNs, 1)
	}
	sess.EndExecution(tok, durNs, 0)
}

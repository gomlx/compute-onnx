// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package onnxbackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/profile"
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

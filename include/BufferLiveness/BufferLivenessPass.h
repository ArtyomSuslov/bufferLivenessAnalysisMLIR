//===- BufferLivenessPass.h - Buffer liveness analysis pass -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef BUFFERLIVENESS_BUFFERLIVENESSPASS_H
#define BUFFERLIVENESS_BUFFERLIVENESSPASS_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {
namespace bufferLiveness {
#define GEN_PASS_DECL
#include "BufferLiveness/BufferLivenessPass.h.inc"

#define GEN_PASS_REGISTRATION
#include "BufferLiveness/BufferLivenessPass.h.inc"
} // namespace bufferLiveness
} // namespace mlir

#endif

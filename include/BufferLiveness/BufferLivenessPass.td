//===- BufferLivenessPass.td - Buffer liveness analysis pass *- tablegen -*===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BUFFERLIVENESS_PASS
#define BUFFERLIVENESS_PASS

include "mlir/Pass/PassBase.td"

def BufferLivenessAnalysis: Pass<"buffer-liveness-analysis", "::mlir::ModuleOp"> {
  let summary = "Performs a buffer liveness analysis.";
  let description = [{
    
  }];
}

#endif // BUFFERLIVENESS_PASS

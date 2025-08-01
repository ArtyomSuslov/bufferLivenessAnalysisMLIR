//===- BufferLivenessPass.cpp - Buffer liveness analysis pass ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "llvm/Support/raw_ostream.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"

#include <functional>
#include <map>

#include "BufferLiveness/BufferLivenessPass.h"

namespace mlir::bufferLiveness {
#define GEN_PASS_DEF_BUFFERLIVENESSANALYSIS
#include "BufferLiveness/BufferLivenessPass.h.inc"

namespace {

void analyzeFunction(func::FuncOp funcOp, AliasAnalysis &aliasAnalysis);

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

class BufferLivenessAnalysis
    : public impl::BufferLivenessAnalysisBase<BufferLivenessAnalysis> {
public:
  using impl::BufferLivenessAnalysisBase<
      BufferLivenessAnalysis>::BufferLivenessAnalysisBase;
  void runOnOperation() override {
    ModuleOp moduleOp = dyn_cast<ModuleOp>(getOperation());
    if (!moduleOp) {
      getOperation()->emitError("The 'BufferIntervalAnalysis' pass must be run on a ModuleOp");
      signalPassFailure();
      return;
    }
    
    AliasAnalysis &aliasAnalysis = getAnalysis<AliasAnalysis>();

    // Sequentially iterate over each function in the module
    for (func::FuncOp funcOp : moduleOp.getOps<func::FuncOp>()) {
      analyzeFunction(funcOp, aliasAnalysis);
    }
  }
};

void analyzeFunction(func::FuncOp funcOp, AliasAnalysis &aliasAnalysis) {
  llvm::outs() << "--- Analyzing liveness intervals for function: @" << funcOp.getName() << " ---\n";

  DenseMap<Operation *, size_t> opNumbers;
  size_t opCounter = 0;
  funcOp.walk([&](Operation *op) {
    opNumbers[op] = opCounter++;
  });

  SmallVector<Value, 32> allocBuffers;
  funcOp.walk([&](memref::AllocOp allocOp) {
    allocBuffers.push_back(allocOp.getResult());
  });

  if (allocBuffers.empty()) {
    llvm::outs() << "No memory allocation operations (memref.alloc) found in the function.\n";
    llvm::outs() << "---------------------------------------------------------\n\n";
    return;
  }
  
  llvm::outs() << "Buffers found: " << allocBuffers.size() << "\n";
  for (Value buffer : allocBuffers) {
    buffer.print(llvm::outs());
    llvm::outs() << "\n";
  }

  SmallVector<Value, 32> allMemValues = allocBuffers;
  funcOp.walk([&](Operation *op) {
      if (auto collapseOp = dyn_cast<memref::CollapseShapeOp>(op))
        allMemValues.push_back(collapseOp.getResult());
      if (auto castOp = dyn_cast<memref::CastOp>(op))
        allMemValues.push_back(castOp.getResult());
  });

  DenseMap<Value, Value> aliasGroups;
  for (Value val : allMemValues) {
    aliasGroups[val] = val;
  }

  std::function<Value(Value)> findSet = [&](Value val) -> Value {
    if (aliasGroups[val] == val) return val;
    return aliasGroups[val] = findSet(aliasGroups[val]);
  };

  auto uniteSets = [&](Value a, Value b) {
    a = findSet(a);
    b = findSet(b);
    if (a != b) aliasGroups[b] = a;
  };

  for (size_t i = 0; i < allMemValues.size(); ++i) {
    for (size_t j = i + 1; j < allMemValues.size(); ++j) {
      if (aliasAnalysis.alias(allMemValues[i], allMemValues[j]).isMust()) {
        uniteSets(allMemValues[i], allMemValues[j]);
      }
    }
  }

  DenseMap<Value, SmallVector<Value, 4>> groups;
  for(Value val : allMemValues) {
    groups[findSet(val)].push_back(val);
  }

  DenseMap<Value, std::pair<size_t, size_t>> mergedIntervals;
  for (auto const& [rep, members] : groups) {
    size_t start = -1, end = 0;
    for (Value member : members) {
      if (auto defOp = member.getDefiningOp()) {
        if (opNumbers.count(defOp)) {
          size_t currentStart = opNumbers[defOp];
          if (start == (size_t)-1 || currentStart < start) {
            start = currentStart;
          }
          end = std::max(end, currentStart);
        }
      }
      for (Operation *user : member.getUsers()) {
        if (opNumbers.count(user)) {
          end = std::max(end, opNumbers[user]);
        }
      }
    }
    mergedIntervals[rep] = {start, end};
  }

  llvm::outs() << "\n--- Alias Analysis and Merged Intervals ---\n";
  for (auto const& [rep, interval] : mergedIntervals) {
    llvm::outs() << "Group (representative ";
    rep.print(llvm::outs());
    llvm::outs() << "): interval = [" 
                 << interval.first << ", " << interval.second 
                 << "]\n";
    
    for (Value member : groups[rep]) {
      if (member == rep) continue;
      llvm::outs() << "  - contains alias ";
      member.print(llvm::outs());
      llvm::outs() << "\n";
    }
  }

  llvm::outs() << "\n--- Analysis Results: Candidates for Memory Co-location ---\n";
  bool foundAnyCandidates = false;

  SmallVector<Value, 16> representatives;
  for (auto const& [rep, interval] : mergedIntervals) {
    representatives.push_back(rep);
  }

  auto intervalsConflict = [](std::pair<size_t, size_t> intA, std::pair<size_t, size_t> intB) {
    return (intA.first <= intB.second) && (intB.first <= intA.second);
  };

  for (size_t i = 0; i < representatives.size(); ++i) {
    for (size_t j = i + 1; j < representatives.size(); ++j) {
      Value repA = representatives[i];
      Value repB = representatives[j];

      llvm::outs() << "Comparing: Group (rep. ";
      repA.print(llvm::outs());
      llvm::outs() << ") and Group (rep. ";
      repB.print(llvm::outs());
      llvm::outs() << ") ... ";

      if (intervalsConflict(mergedIntervals[repA], mergedIntervals[repB])) {
        llvm::outs() << "CONFLICT.\n";
      } else {
        foundAnyCandidates = true;
        llvm::outs() << "DO NOT CONFLICT and can share memory.\n";
      }
    }
  }
  
  if (!foundAnyCandidates && representatives.size() > 1) {
    llvm::outs() << "No non-conflicting buffer groups found for co-location.\n";
  } else if (representatives.size() <= 1) {
    llvm::outs() << "Not enough buffer groups to compare.\n";
  }
  
  llvm::outs() << "---------------------------------------------------------\n\n";
}

} // namespace
} // namespace mlir::bufferLiveness

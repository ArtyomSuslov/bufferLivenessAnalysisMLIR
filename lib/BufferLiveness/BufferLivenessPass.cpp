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
#include "mlir/IR/Block.h"

#include <functional>
#include <map>

//#define DEBUG_PRINT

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
    ModuleOp moduleOp = getOperation();
    AliasAnalysis &aliasAnalysis = getAnalysis<AliasAnalysis>();

    for (func::FuncOp funcOp : moduleOp.getOps<func::FuncOp>()) {
      if (funcOp.isExternal()) continue;
      analyzeFunction(funcOp, aliasAnalysis);
    }
  }
};

void analyzeFunction(func::FuncOp funcOp, AliasAnalysis &aliasAnalysis) {
  llvm::errs() << "--- Analyzing liveness conflicts for function: @" << funcOp.getName() << " ---\n";

  // Step 1: Gather all the MemRefType values.
  SmallVector<Value, 32> allMemValues;
  funcOp.walk([&](Operation *op) {
    for (OpResult result : op->getResults())
      if (mlir::isa<MemRefType>(result.getType())) allMemValues.push_back(result);
  });
  
  for (BlockArgument arg : funcOp.getArguments()) {
    if (mlir::isa<MemRefType>(arg.getType())) allMemValues.push_back(arg);
  }

  // printring all of them
  llvm::errs() << "\n--- Initial Scan: Found MemRef Values ---\n";
  llvm::errs() << "Total found: " << allMemValues.size() << "\n";
  for (Value memrefVal : allMemValues) {
    llvm::errs() << "  - ";
    memrefVal.print(llvm::errs());
    llvm::errs() << "\n";
  }

  if (allMemValues.size() <= 1) {
    llvm::errs() << "\nNot enough MemRef values to analyze for co-location.\n";
    llvm::errs() << "---------------------------------------------------------\n\n";
    return;
  }
  
  // Step 2: Using disjoint-set data structure and alias analysis to get 
  //         groups of values sharing the same disk space.
  DenseMap<Value, Value> aliasRoots;
  for (Value val : allMemValues) aliasRoots[val] = val;

  // findSet and uniteSets functions for disjoint-set
  std::function<Value(Value)> findSet = [&](Value val) -> Value {
    if (aliasRoots[val] == val) return val;
    return aliasRoots[val] = findSet(aliasRoots[val]);
  };
  auto uniteSets = [&](Value a, Value b) {
    a = findSet(a); b = findSet(b);
    if (a != b) aliasRoots[b] = a;
  };

  for (size_t i = 0; i < allMemValues.size(); ++i) {
    for (size_t j = i + 1; j < allMemValues.size(); ++j) {
      if (aliasAnalysis.alias(allMemValues[i], allMemValues[j]).isMust()) {
        uniteSets(allMemValues[i], allMemValues[j]);
      }
    }
  }

  // creating groups for values that were created by alloc'ing
  DenseMap<Value, SmallVector<Value, 4>> groups;
  for(Value val : allMemValues) {
    Value root = findSet(val);
    if (root.getDefiningOp() && isa<memref::AllocOp>(root.getDefiningOp())) {
      groups[root].push_back(val);
    } else if (auto arg = mlir::dyn_cast<BlockArgument>(root)) {
      // if we want to track memref's in arguments
    }
  }

  // printing all the groups we have found
  llvm::errs() << "\n--- Alias Analysis Results: Buffer Groups ---\n";
  int group_idx = 0;
  for (const auto &group_pair : groups) {
    Value rep = group_pair.first;
    const auto &members = group_pair.second;

    llvm::errs() << "Group " << ++group_idx << " (Representative: ";
    rep.print(llvm::errs());
    llvm::errs() << "):\n";

    for (Value member : members) {
      llvm::errs() << "  - Member: ";
      member.print(llvm::errs());
      llvm::errs() << "\n";
    }

    llvm::errs() << "\n";
  }

  SmallVector<Value, 16> representatives;
  for (const auto& pair : groups) {
      representatives.push_back(pair.first);
  }

  if (representatives.size() <= 1) {
    llvm::errs() << "Not enough buffer allocation groups to compare.\n";
    llvm::errs() << "---------------------------------------------------------\n\n";
    return;
  }

  // Step 3: Performing liveness analysis. conflicts[reprA][reprB] == true means
  //         that groups with those representatives can't share any disk space
  Liveness liveness(funcOp);
  DenseMap<Value, DenseMap<Value, bool>> conflicts;

  for (size_t i = 0; i < representatives.size(); ++i) {
    for (size_t j = i + 1; j < representatives.size(); ++j) {
      Value repA = representatives[i];
      Value repB = representatives[j];

      conflicts[repA][repB] = false;

      const auto &membersA = groups[repA];
      const auto &membersB = groups[repB];

      #ifdef DEBUG_PRINT
      llvm::errs() << "\nObserving groups with repr: ";
      repA.print(llvm::errs());
      llvm::errs() << " and ";
      repB.print(llvm::errs());
      llvm::errs() << "\n";
      #endif

      funcOp.walk([&](Operation *op) {
        // if we have found a conflict for these groups, then interrupt
        if (conflicts[repA][repB]) return WalkResult::interrupt();

        Block *currentBlock = op->getBlock();
        const LivenessBlockInfo *blockInfo = liveness.getLiveness(currentBlock);
        if (!blockInfo) return WalkResult::advance();

        // get all the values that are alive in this block
        Liveness::ValueSetT liveValues = blockInfo->currentlyLiveValues(op);

        #ifdef DEBUG_PRINT
        // Debug print: see all live values in each block
        llvm::errs() << "At operation: ";
        op->print(llvm::errs(), OpPrintingFlags().useLocalScope());
        llvm::errs() << "\n  Live values: {\n";
        for (Value v : liveValues) {
          llvm::errs() << "    - ";
          v.print(llvm::errs());
          llvm::errs() << "\n";
        }
        llvm::errs() << "  }\n";
        #endif

        bool liveA = false;
        for (Value memberA : membersA) {
          if (liveValues.count(memberA)) {
            liveA = true;
            break;
          }
        }
        
        // if group A is not alive then there can't be any conflicts
        if (!liveA) return WalkResult::advance();

        bool liveB = false;
        for (Value memberB : membersB) {
          if (liveValues.count(memberB)) {
            liveB = true;
            break;
          }
        }

        if (liveA && liveB) {
          conflicts[repA][repB] = true;
          #ifdef DEBUG_PRINT
          llvm::errs() << "  -> CONFLICT: both groups are live here!\n";
          #endif
        }
        
        return WalkResult::advance();
      });
      #ifdef DEBUG_PRINT
      llvm::errs() << "\n=====================================\n";
      #endif
    }
  }

  // Step 4: Print the results of analysis.
  llvm::errs() << "\n--- Analysis Results: Candidates for Memory Co-location ---\n";
  bool foundAnyCandidates = false;
  for (size_t i = 0; i < representatives.size(); ++i) {
    for (size_t j = i + 1; j < representatives.size(); ++j) {
      Value repA = representatives[i];
      Value repB = representatives[j];

      if (!conflicts[repA][repB]) {
        foundAnyCandidates = true;
        llvm::errs() << "Groups with representatives ";
        repA.printAsOperand(llvm::errs(), mlir::OpPrintingFlags());
        llvm::errs() << " and ";
        repB.printAsOperand(llvm::errs(), mlir::OpPrintingFlags());
        llvm::errs() << " DO NOT CONFLICT and can share memory.\n";
      }
    }
  }

  if (!foundAnyCandidates) {
    llvm::errs() << "No non-conflicting buffer groups found for co-location.\n";
  }
  
  llvm::errs() << "---------------------------------------------------------\n\n";
}

} // namespace (anonymous)
} // namespace mlir::bufferLiveness
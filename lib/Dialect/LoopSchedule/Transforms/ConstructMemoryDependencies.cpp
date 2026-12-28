//===- ConstructMemoryDependencies.cpp - Dependencies pass ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implements the ConstructMemoryDependencies pass.
//
//===----------------------------------------------------------------------===//

#include "circt/Analysis/NameAnalysis.h"
#include "circt/Dialect/LoopSchedule/LoopScheduleAttributes.h"
#include "circt/Dialect/LoopSchedule/LoopScheduleOps.h"
#include "circt/Dialect/LoopSchedule/LoopSchedulePasses.h"
#include "circt/Scheduling/Algorithms.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineMemoryOpInterfaces.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/LoopLikeInterface.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Casting.h"
#include <limits>
#include <set>

namespace circt {
namespace loopschedule {
#define GEN_PASS_DEF_CONSTRUCTMEMORYDEPENDENCIES
#include "circt/Dialect/LoopSchedule/LoopSchedulePasses.h.inc"
} // namespace loopschedule
} // namespace circt

using namespace circt;
using namespace loopschedule;
using namespace mlir;
using namespace mlir::affine;

//===----------------------------------------------------------------------===//
// Pass implementation
//===----------------------------------------------------------------------===//

namespace {
struct ConstructMemoryDependenciesPass
    : public circt::loopschedule::impl::ConstructMemoryDependenciesBase<ConstructMemoryDependenciesPass> {
  void runOnOperation() override;
};
} // end anonymous namespace

/// Returns the closest surrounding block common to `opA` and `opB`. `opA` and
/// `opB` should be in the same affine scope. Returns nullptr if such a block
/// does not exist (when the two ops are in different blocks of an op starting
/// an `AffineScope`).
static Block *getCommonBlockInAffineScope(Operation *opA, Operation *opB) {
  // Get the chain of ancestor blocks for the given `MemRefAccess` instance. The
  // chain extends up to and includnig an op that starts an affine scope.
  auto getChainOfAncestorBlocks =
      [&](Operation *op, SmallVectorImpl<Block *> &ancestorBlocks) {
        Block *currBlock = op->getBlock();
        // Loop terminates when the currBlock is nullptr or its parent operation
        // holds an affine scope.
        while (currBlock &&
               !currBlock->getParentOp()->hasTrait<OpTrait::AffineScope>()) {
          ancestorBlocks.push_back(currBlock);
          currBlock = currBlock->getParentOp()->getBlock();
        }
        assert(currBlock &&
               "parent op starting an affine scope is always expected");
        ancestorBlocks.push_back(currBlock);
      };

  // Find the closest common block.
  SmallVector<Block *, 4> srcAncestorBlocks, dstAncestorBlocks;
  getChainOfAncestorBlocks(opA, srcAncestorBlocks);
  getChainOfAncestorBlocks(opB, dstAncestorBlocks);

  Block *commonBlock = nullptr;
  for (int i = srcAncestorBlocks.size() - 1, j = dstAncestorBlocks.size() - 1;
       i >= 0 && j >= 0 && srcAncestorBlocks[i] == dstAncestorBlocks[j];
       i--, j--)
    commonBlock = srcAncestorBlocks[i];

  return commonBlock;
}

/// Whether `a` executes before `b` in program order (within one iteration
/// of the loops around both).
static bool appearsBefore(Operation *a, Operation *b) {
  for (Operation *x = a; x; x = x->getParentOp())
    for (Operation *y = b; y; y = y->getParentOp())
      if (x->getBlock() == y->getBlock())
        return x != y && x->isBeforeInBlock(y);
  return false;
}

/// The innermost loop around both, of whatever kind; null if there is none.
static Operation *nearestCommonLoop(Operation *a, Operation *b) {
  for (Operation *loop = a->getParentOfType<LoopLikeOpInterface>(); loop;
       loop = loop->getParentOfType<LoopLikeOpInterface>())
    if (loop->isAncestor(b))
      return loop;
  return nullptr;
}

namespace {
struct MemoryDependence {
  MemoryDependence(StringRef source, unsigned int distance,
                   unsigned outerDepth = 0, ArrayRef<int64_t> innerDist = {})
      : source(source), distance(distance), outerDepth(outerDepth),
        innerDist(innerDist) {}
  StringRef source;
  unsigned int distance;
  /// Non-zero for a dependence carried by an outer loop: that loop's depth,
  /// and the distance lower bounds in the loops below it (see
  /// LoopScheduleAccessOp).
  unsigned outerDepth;
  SmallVector<int64_t> innerDist;

  friend bool operator<(const MemoryDependence &lhs,
                        const MemoryDependence &rhs) {
    return std::tie(lhs.source, lhs.distance, lhs.outerDepth, lhs.innerDist) <
           std::tie(rhs.source, rhs.distance, rhs.outerDepth, rhs.innerDist);
  }
};
} // namespace

using MemoryDependenceResult = std::map<StringRef, std::set<MemoryDependence>>;

static bool isLoadLike(Operation *op) {
  return isa<memref::LoadOp, AffineReadOpInterface, LoadInterface>(op);
}

/// True if this read-after-read pair still needs an ordering edge. Reordering
/// two reads of a random-access memory is free — which is why RAR pairs are
/// dropped below — but a DESTRUCTIVE read (a FIFO pop) hands out the head
/// element, so the two reads would swap data. Either side declaring it is
/// enough: they are reads of the same memory.
static bool orderedReadPair(Operation *source, Operation *destination) {
  auto ordered = [](Operation *op) {
    auto load = dyn_cast<LoadInterface>(op);
    return load && load.readsAreOrdered();
  };
  return ordered(source) || ordered(destination);
}

/// The access's subscript vector when it composes to compile-time
/// constants — the shape every access in a fully-unrolled /
/// trip-1-promoted body has (the constants typically arrive through
/// affine.apply chains, hence the full composition). For such pairs "may
/// they touch the same element" is integer equality per dimension; no
/// constraint system needed. Composition is memoized per operation: the
/// pair loops would otherwise recompute it O(n^2) times.
using ConstantIndexCache =
    llvm::DenseMap<Operation *, std::optional<SmallVector<int64_t, 4>>>;

// Returned BY VALUE: a reference into the DenseMap would be invalidated
// when the caller's second lookup rehashes the table.
static std::optional<SmallVector<int64_t, 4>>
getConstantAccessIndices(Operation *op, ConstantIndexCache &cache) {
  auto it = cache.find(op);
  if (it != cache.end())
    return it->second;

  MemRefAccess access(op);
  AffineValueMap valueMap;
  access.getAccessMap(&valueMap);
  AffineMap map = valueMap.getAffineMap();
  SmallVector<Value, 4> operands(valueMap.getOperands());
  fullyComposeAffineMapAndOperands(&map, &operands);
  // Composition folds through affine.apply chains but leaves plain
  // constant operands (arith.constant index) as dims/symbols; substitute
  // them so a fully-constant access actually reads as one.
  {
    MLIRContext *ctx = map.getContext();
    SmallVector<AffineExpr, 4> dimRepl, symRepl;
    for (unsigned i = 0; i < map.getNumDims(); ++i) {
      if (auto c = getConstantIntValue(operands[i]))
        dimRepl.push_back(getAffineConstantExpr(*c, ctx));
      else
        dimRepl.push_back(getAffineDimExpr(i, ctx));
    }
    for (unsigned i = 0; i < map.getNumSymbols(); ++i) {
      if (auto c = getConstantIntValue(operands[map.getNumDims() + i]))
        symRepl.push_back(getAffineConstantExpr(*c, ctx));
      else
        symRepl.push_back(getAffineSymbolExpr(i, ctx));
    }
    map = map.replaceDimsAndSymbols(dimRepl, symRepl, map.getNumDims(),
                                    map.getNumSymbols());
  }
  map = simplifyAffineMap(map);

  std::optional<SmallVector<int64_t, 4>> indices;
  SmallVector<int64_t, 4> constants;
  bool allConstant = true;
  for (AffineExpr e : map.getResults()) {
    auto c = dyn_cast<AffineConstantExpr>(e);
    if (!c) {
      allConstant = false;
      break;
    }
    constants.push_back(c.getValue());
  }
  if (allConstant)
    indices = std::move(constants);
  return cache.try_emplace(op, std::move(indices)).first->second;
}

/// The closest loop around `op`, or null.
static Operation *parentLoop(Operation *op) {
  auto loop = op->getParentOfType<LoopLikeOpInterface>();
  return loop ? loop.getOperation() : nullptr;
}

/// The depth of `loop` among every loop around it (1 = outermost).
static unsigned loopDepth(Operation *loop) {
  unsigned depth = 1;
  while ((loop = parentLoop(loop)))
    ++depth;
  return depth;
}

/// The access an op makes in its LOGICAL shape, where allocation recorded
/// one: a multi-dimensional memref linearized onto a 1-D port keeps its
/// original map (`loopschedule.logical_map`, over the op's own map
/// operands) and shape (`loopschedule.logical_shape`). Under memref
/// semantics every subscript is in bounds on its own, so two accesses touch
/// one element exactly when each subscript agrees; the linearized map
/// cannot say so for a runtime-bounded minor dimension (fdtd_2d's
/// `ey[i][j]`, `i*80 + j` with j below a runtime NY, would let row i reach
/// row i+1). The logical access is a stand-in `affine.load`/`affine.store`
/// of a placeholder memref of that shape, placed just before the op, so the
/// loops around and the order in its block are the op's own; null where
/// the op has no logical form, or one no longer matching its map (a later
/// rewrite of the access).
struct LogicalAccesses {
  llvm::DenseMap<Operation *, Operation *> standIns;
  llvm::DenseMap<std::pair<Value, Type>, Value> placeholders;
  SmallVector<Operation *> created;

  Operation *get(Operation *op) {
    auto [it, inserted] = standIns.try_emplace(op, nullptr);
    if (inserted)
      it->second = build(op);
    return it->second;
  }

  ~LogicalAccesses() {
    for (Operation *op : llvm::reverse(created))
      op->erase();
  }

private:
  Operation *build(Operation *op) {
    auto mapAttr = op->getAttrOfType<AffineMapAttr>("loopschedule.logical_map");
    auto shapeAttr =
        op->getAttrOfType<DenseI64ArrayAttr>("loopschedule.logical_shape");
    if (!mapAttr || !shapeAttr)
      return nullptr;
    AffineMap logical = mapAttr.getValue();
    ArrayRef<int64_t> shape = shapeAttr.asArrayRef();
    AffineMap actual;
    Value memref, stored;
    ValueRange operands;
    if (auto read = dyn_cast<AffineReadOpInterface>(op)) {
      actual = read.getAffineMap();
      memref = read.getMemRef();
      operands = read.getMapOperands();
    } else if (auto write = dyn_cast<AffineWriteOpInterface>(op)) {
      actual = write.getAffineMap();
      memref = write.getMemRef();
      operands = write.getMapOperands();
      stored = write.getValueToStore();
    } else {
      return nullptr;
    }
    // The logical map, linearized row-major, must still be the op's map.
    MLIRContext *ctx = op->getContext();
    if (shape.empty() || logical.getNumResults() != shape.size() ||
        actual.getNumResults() != 1 ||
        logical.getNumDims() != actual.getNumDims() ||
        logical.getNumSymbols() != actual.getNumSymbols() ||
        llvm::any_of(shape, [](int64_t d) { return d <= 0; }))
      return nullptr;
    AffineMap flatten = AffineMap::get(
        shape.size(), 0, makeCanonicalStridedLayoutExpr(shape, ctx));
    AffineExpr diff =
        flatten.compose(logical).getResult(0) - actual.getResult(0);
    diff =
        simplifyAffineExpr(diff, actual.getNumDims(), actual.getNumSymbols());
    auto zero = dyn_cast<AffineConstantExpr>(diff);
    if (!zero || zero.getValue() != 0)
      return nullptr;

    Type elemTy = stored ? stored.getType()
                         : cast<AffineReadOpInterface>(op).getValue().getType();
    auto memTy = MemRefType::get(shape, elemTy);
    Value &placeholder = placeholders[{memref, memTy}];
    if (!placeholder) {
      OpBuilder b(ctx);
      b.setInsertionPointAfterValue(memref);
      auto cast =
          UnrealizedConversionCastOp::create(b, op->getLoc(), memTy, memref);
      created.push_back(cast);
      placeholder = cast.getResult(0);
    }
    OpBuilder b(op);
    Operation *standIn =
        stored ? AffineStoreOp::create(b, op->getLoc(), stored, placeholder,
                                       logical, operands)
                     .getOperation()
               : AffineLoadOp::create(b, op->getLoc(), placeholder, logical,
                                      operands)
                     .getOperation();
    created.push_back(standIn);
    return standIn;
  }
};

static void checkAffineAccessPair(Operation *source, Operation *destination,
                                  MemoryDependenceResult &results,
                                  NameAnalysis &nameAnalysis,
                                  bool isIntraIteration,
                                  ConstantIndexCache &constIndexCache,
                                  LogicalAccesses &logical) {
  if (source == destination)
    return;

  auto sourceIsSchedInterface = isa<SchedulableAffineInterface>(source);
  auto destIsSchedInterface = isa<SchedulableAffineInterface>(destination);

  if (sourceIsSchedInterface != destIsSchedInterface)
    return;

  if (sourceIsSchedInterface && destIsSchedInterface) {
    auto srcInterface = cast<SchedulableAffineInterface>(source);
    if (!srcInterface.hasDependence(destination))
      return;
  }

  // source->dump();
  // destination->dump();
  // llvm::errs() << "isIntraIteration: " << isIntraIteration << "\n";

  // Read-after-read pairs carry no scheduling constraint (the non-affine
  // driver already skips them); without this, a fully-unrolled body with
  // N loads of one memory pays N^2 dependence solves for edges the
  // scheduler never needed. Destructive reads are the exception — see
  // `orderedReadPair`. So is one that says it depends on a load whose memory
  // reads for it: they share a port, which the schedule cannot see.
  bool readsOthers = source->hasAttr("loopschedule.reads_others") ||
                     destination->hasAttr("loopschedule.reads_others");
  if (isLoadLike(source) && isLoadLike(destination) &&
      !orderedReadPair(source, destination) && !readsOthers)
    return;

  // An access that stands for more words than the one its index names (a
  // `loopschedule.reads_others` load, whose memory reads them for it) meets
  // any other of that memory: within an iteration what comes before it, and
  // across iterations from one to the next.
  if (readsOthers) {
    if (isIntraIteration ? appearsBefore(source, destination)
                         : nearestCommonLoop(source, destination) != nullptr)
      results[nameAnalysis.getOperationName(destination)].emplace(
          nameAnalysis.getOperationName(source), isIntraIteration ? 0 : 1);
    return;
  }

  // Look for inter-iteration dependences on the same memory location.
  MemRefAccess src(source);
  MemRefAccess dst(destination);

  if (!sourceIsSchedInterface && !destIsSchedInterface) {
    if (dst.memref != src.memref) {
      // llvm::errs() << "=======================================\n";
      return;
    }
  }

  // Constant-subscript fast path: when both access maps compose to
  // constants (every access in a fully-unrolled body does), provable
  // disjointness is per-dimension integer inequality — skip the
  // Presburger machinery. Same-address pairs deliberately FALL THROUGH
  // to the full check so the ordering/depth semantics of the result stay
  // bit-identical.
  if (auto srcIdx = getConstantAccessIndices(source, constIndexCache)) {
    auto dstIdx = getConstantAccessIndices(destination, constIndexCache);
    if (dstIdx && *srcIdx != *dstIdx)
      return;
  }

  // Both linearized from one logical shape: compare subscript by subscript.
  if (Operation *srcLogical = logical.get(source)) {
    Operation *dstLogical = logical.get(destination);
    if (dstLogical && source->getAttr("loopschedule.logical_shape") ==
                          destination->getAttr("loopschedule.logical_shape")) {
      src = MemRefAccess(srcLogical);
      dst = MemRefAccess(dstLogical);
    }
  }

  // Hack to avoid having to copy the checkMemrefAccessDependence function
  dst.memref = src.memref;
  FlatAffineValueConstraints dependenceConstraints;
  SmallVector<DependenceComponent, 2> depComps;

  // Requested depth might not be a valid comparison if they do not belong
  // to the same loop nest
  auto numCommonLoops = getNumCommonSurroundingLoops(*source, *destination);

  // The analysis below goes by the affine loops around both. If the nearest is
  // of another kind (its bounds are read from memory, say), an affine index does
  // not depend on it: two that meet in one iteration of the affine loops do so
  // in each of its own, and it carries the dependence.
  if (Operation *nearest = nearestCommonLoop(source, destination);
      !isIntraIteration && nearest && !isa<AffineForOp>(nearest)) {
    bool inOrder = appearsBefore(source, destination);
    FlatAffineValueConstraints constraints;
    DependenceResult meets = checkMemrefAccessDependence(
        inOrder ? src : dst, inOrder ? dst : src, numCommonLoops + 1,
        &constraints, /*dependenceComponents=*/nullptr, false);
    if (meets.value != DependenceResult::NoDependence)
      results[nameAnalysis.getOperationName(destination)].emplace(
          nameAnalysis.getOperationName(source), 1);
  }

  if (!isIntraIteration && numCommonLoops < 1) {
    // llvm::errs() << "=======================================\n";
    return;
  }

  auto depth = isIntraIteration ? numCommonLoops + 1 : numCommonLoops;

  DependenceResult result = checkMemrefAccessDependence(
      src, dst, depth, &dependenceConstraints, &depComps, false);

  // An analysis failure (an access under an `scf.if`, which affine analysis
  // does not model) proves nothing: assume the dependence, at distance 1
  // across iterations, or within one when the source comes first.
  if (result.value == DependenceResult::Failure) {
    if (isIntraIteration && !appearsBefore(source, destination))
      return;
    results[nameAnalysis.getOperationName(destination)].emplace(
        nameAnalysis.getOperationName(source), isIntraIteration ? 0 : 1);
    return;
  }
  if (hasDependence(result)) {
    if (!isIntraIteration) {
      assert(!depComps.empty());
      results[nameAnalysis.getOperationName(destination)].emplace(
          nameAnalysis.getOperationName(source), depComps.back().lb.value());
    } else {
      results[nameAnalysis.getOperationName(destination)].emplace(
          nameAnalysis.getOperationName(source), 0);
    }
  }
  if (isIntraIteration)
    return;

  // Dependences carried by an outer common loop. A pipeline over the inner
  // loop never sees them (it drains before the outer loop moves on), but
  // flattening the nest into one pipeline does: record each with the
  // distance bounds the flattener needs to place it in the merged loop.
  for (unsigned outer = 1; outer < numCommonLoops; ++outer) {
    FlatAffineValueConstraints outerConstraints;
    SmallVector<DependenceComponent, 2> outerComps;
    DependenceResult outerResult = checkMemrefAccessDependence(
        src, dst, outer, &outerConstraints, &outerComps, false);
    if (!hasDependence(outerResult))
      continue;
    // Depths count every loop, as the flattener (on scf.while) does; a
    // non-affine loop in between gets an unknown bound.
    Operation *carrier = outerComps[outer - 1].op;
    SmallVector<Operation *> below;
    for (Operation *loop = outerComps.back().op; loop && loop != carrier;
         loop = parentLoop(loop))
      below.push_back(loop);
    // The bounds are rational ones. Of an index with a remainder or a quotient
    // (`(16 * i + j) mod 8`) the least distance may well be larger: the first one
    // that there are iterations for.
    FlatAffineValueConstraints whole;
    (void)checkMemrefAccessDependence(src, dst, outer, &whole,
                                      /*dependenceComponents=*/nullptr, false);
    unsigned numSrcDims = affine::getNestingDepth(src.opInst);
    auto tighten = [&](unsigned level, int64_t least) {
      constexpr unsigned most = 64;
      for (unsigned i = 0; i < most && whole.getNumLocalVars(); ++i, ++least) {
        FlatAffineValueConstraints at(whole);
        SmallVector<int64_t> eq(at.getNumCols(), 0);
        eq[level] = -1;
        eq[numSrcDims + level] = 1;
        eq.back() = -least;
        at.addEquality(eq);
        if (!at.isIntegerEmpty())
          break;
      }
      return least;
    };
    SmallVector<int64_t> inner;
    for (Operation *loop : llvm::reverse(below)) {
      const auto *comp = llvm::find_if(
          outerComps, [&](const DependenceComponent &c) { return c.op == loop; });
      // Unbounded below (or unknown): INT64_MIN.
      inner.push_back(comp != outerComps.end() && comp->lb
                              && *comp->lb != std::numeric_limits<int64_t>::min()
                          ? tighten(comp - outerComps.begin(), *comp->lb)
                          : std::numeric_limits<int64_t>::min());
    }
    results[nameAnalysis.getOperationName(destination)].emplace(
        nameAnalysis.getOperationName(source),
        std::max<int64_t>(outerComps[outer - 1].lb.value_or(1), 1),
        loopDepth(carrier), inner);
  }
}

static Value getMemoryValue(Operation *op) {
  if (auto memrefLoad = dyn_cast<memref::LoadOp>(op)) {
    return memrefLoad.getMemref();
  }
  if (auto memrefStore = dyn_cast<memref::StoreOp>(op)) {
    return memrefStore.getMemref();
  }
  if (auto affineLoad = dyn_cast<AffineLoadOp>(op)) {
    return affineLoad.getMemref();
  }
  if (auto affineStore = dyn_cast<AffineStoreOp>(op)) {
    return affineStore.getMemref();
  }
  op->dump();
  assert(false && "Op does not have memref");
}

static bool isLoad(Operation *op) {
  return isa<memref::LoadOp, AffineReadOpInterface, LoadInterface>(op);
}

static void checkNonAffineAccessPair(Operation *source, Operation *destination,
                                     MemoryDependenceResult &results,
                                     NameAnalysis &nameAnalysis,
                                     bool isIntraIteration) {
  if (source == destination)
    return;

  auto sourceIsSchedInterface =
      isa<SchedulableAffineInterface, LoadInterface, StoreInterface>(source);
  auto destIsSchedInterface =
      isa<SchedulableAffineInterface, LoadInterface, StoreInterface>(
          destination);

  if (sourceIsSchedInterface != destIsSchedInterface)
    return;

  if (auto srcInterface = dyn_cast<StoreInterface>(source)) {
    if (auto dstInterface = dyn_cast<StoreInterface>(destination)) {
      if (isIntraIteration) {
        if (auto *commonBlock =
                getCommonBlockInAffineScope(source, destination)) {

          Operation *srcOrAncestor =
              commonBlock->findAncestorOpInBlock(*source);
          Operation *dstOrAncestor =
              commonBlock->findAncestorOpInBlock(*destination);
          if (srcOrAncestor == nullptr || dstOrAncestor == nullptr)
            return;

          // Check if the src or its ancestor is before the dst or its ancestor.
          if (srcOrAncestor->isBeforeInBlock(dstOrAncestor) &&
              dstInterface.hasControlDependence(srcInterface)) {
            results[nameAnalysis.getOperationName(destination)].emplace(
                nameAnalysis.getOperationName(source), 0);
          }
        }
      }
    }
  }

  if (isa<SchedulableAffineInterface>(source) &&
      isa<SchedulableAffineInterface>(destination))
    return;

  if (auto srcInterface = dyn_cast<SchedulableAffineInterface>(source)) {
    if (!srcInterface.hasDependence(destination))
      return;
  }

  if (auto srcInterface = dyn_cast<LoadInterface>(source)) {
    if (!srcInterface.hasDependence(destination))
      return;
  }

  if (auto srcInterface = dyn_cast<StoreInterface>(source)) {
    if (!srcInterface.hasDependence(destination))
      return;
  }

  if (!sourceIsSchedInterface) {
    if (getMemoryValue(source) != getMemoryValue(destination))
      return;
  }

  // Requested depth might not be a valid comparison if they do not belong
  // to the same loop nest
  auto numCommonLoops = getNumCommonSurroundingLoops(*source, *destination);

  if (!isIntraIteration && numCommonLoops < 1 &&
      !nearestCommonLoop(source, destination))
    return;

  // source->dump();
  // destination->dump();
  // llvm::errs() << "isIntraIteration: " << isIntraIteration << "\n";
  // llvm::errs() << "source is load: " << isLoad(source) << "\n";
  // llvm::errs() << "dest is load: " << isLoad(destination) << "\n";
  // llvm::errs() << "=======================================\n";

  // We don't care about RAR dependencies, unless the reads are destructive
  // (see `orderedReadPair`).
  if (isLoad(source) && isLoad(destination) &&
      !orderedReadPair(source, destination))
    return;

  if (auto *commonBlock = getCommonBlockInAffineScope(source, destination)) {

    Operation *srcOrAncestor = commonBlock->findAncestorOpInBlock(*source);
    Operation *dstOrAncestor = commonBlock->findAncestorOpInBlock(*destination);
    if (srcOrAncestor == nullptr || dstOrAncestor == nullptr)
      return;

    // Check if the dst or its ancestor is before the src or its ancestor.
    // We want to dst to be before the src to insert iter-iteration deps.
    if (!isIntraIteration && dstOrAncestor->isBeforeInBlock(srcOrAncestor)) {
      results[nameAnalysis.getOperationName(destination)].emplace(
          nameAnalysis.getOperationName(source), 1);
    } else if (isIntraIteration &&
               srcOrAncestor->isBeforeInBlock(dstOrAncestor)) {
      results[nameAnalysis.getOperationName(destination)].emplace(
          nameAnalysis.getOperationName(source), 0);
    }
  }
}

static void insertDependencies(const MemoryDependenceResult &results,
                               ImplicitLocOpBuilder builder) {

  for (const auto &val : results) {
    auto destNameRef = val.first;
    auto destName = builder.getStringAttr(destNameRef);
    auto dependencies = val.second;
    auto dependsOn = LoopScheduleDependsOnOp::create(builder, destName);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(dependsOn.getBodyBlock());
    for (auto dep : dependencies) {
      auto sourceNameRef = dep.source;
      auto sourceName = builder.getStringAttr(sourceNameRef);
      auto dist =
          dep.distance > 0 ? builder.getI64IntegerAttr(dep.distance) : nullptr;
      IntegerAttr outerDepth;
      DenseI64ArrayAttr innerDist;
      if (dep.outerDepth) {
        outerDepth = builder.getI64IntegerAttr(dep.outerDepth);
        innerDist = builder.getDenseI64ArrayAttr(dep.innerDist);
      }
      LoopScheduleAccessOp::create(builder, sourceName, dist, outerDepth,
                                   innerDist);
    }
  }
}

void ConstructMemoryDependenciesPass::runOnOperation() {
  auto funcOp = getOperation();
  auto nameAnalysis = getAnalysis<NameAnalysis>();

  MemoryDependenceResult results;

  // Collect affine loops grouped by nesting depth.
  std::vector<SmallVector<AffineForOp, 2>> depthToLoops;
  mlir::affine::gatherLoops(funcOp, depthToLoops);

  // Collect load and store operations to check.
  SmallVector<Operation *> affineOps;
  funcOp.walk([&](Operation *op) {
    if (isa<AffineReadOpInterface, AffineWriteOpInterface>(op))
      affineOps.push_back(op);
  });

  // For each depth, check memref accesses.
  ConstantIndexCache constIndexCache;
  {
    LogicalAccesses logical;
    for (auto *source : affineOps) {
      for (auto *destination : affineOps) {
        checkAffineAccessPair(source, destination, results, nameAnalysis, false,
                              constIndexCache, logical);
        checkAffineAccessPair(source, destination, results, nameAnalysis, true,
                              constIndexCache, logical);
      }
    }
  }

  // Collect load and store operations to check.
  SmallVector<Operation *> memrefOps;
  funcOp.walk([&](Operation *op) {
    if (isa<memref::LoadOp, memref::StoreOp, AffineLoadOp, AffineStoreOp,
            SchedulableAffineInterface, StoreInterface, LoadInterface>(op))
      memrefOps.push_back(op);
  });

  // For each depth, check memref accesses.
  for (auto *source : memrefOps) {
    for (auto *destination : memrefOps) {
      checkNonAffineAccessPair(source, destination, results, nameAnalysis,
                               false);
      checkNonAffineAccessPair(source, destination, results, nameAnalysis,
                               true);
    }
  }

  if (results.empty())
    return;

  ImplicitLocOpBuilder builder(funcOp.getLoc(), &getContext());
  builder.setInsertionPoint(funcOp);
  auto depOpNameAttr = builder.getStringAttr(funcOp.getName() + "_deps");
  auto dependencies =
      LoopScheduleDependenciesOp::create(builder, depOpNameAttr);
  builder.setInsertionPointToEnd(dependencies.getBodyBlock());

  insertDependencies(results, builder);
  auto symbolName = builder.getAttr<FlatSymbolRefAttr>(depOpNameAttr);
  funcOp->setAttr("loopschedule.dependencies", symbolName);
}

std::unique_ptr<mlir::Pass>
circt::loopschedule::createConstructMemoryDependenciesPass() {
  return std::make_unique<ConstructMemoryDependenciesPass>();
}

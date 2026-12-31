//===- LoopScheduleToFSM.cpp - LoopSchedule to FSM conversion pass --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is the main LoopSchedule to FSM + HW Conversion Pass Implementation.
//
//===----------------------------------------------------------------------===//

#include "circt/Analysis/OperatorLibraryAnalysis.h"
#include "circt/Conversion/LoopScheduleToFSM.h"
#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/FSM/FSMDialect.h"
#include "circt/Dialect/FSM/FSMOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/LoopSchedule/HWMemoryLoweringState.h"
#include "circt/Dialect/LoopSchedule/LoopScheduleOps.h"
#include "circt/Dialect/LoopSchedule/Utils.h"
#include "circt/Dialect/OpLib/OpLibOps.h"
#include "circt/Dialect/Seq/SeqDialect.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "circt/Dialect/Verif/VerifOps.h"
#include "circt/Support/BackedgeBuilder.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

#define DEBUG_TYPE "lower-loopschedule-to-fsm"

namespace circt {
#define GEN_PASS_DEF_LOOPSCHEDULETOFSM
#include "circt/Conversion/Passes.h.inc"
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace circt::loopschedule;

namespace {

/// Per-dim address widths for a memref. Each dim contributes
/// `max(1, ceil_log2(dim_size))` so that even size-1 dims have a valid
/// 1-bit signal on the loop hw.module ports. The hlmem itself uses
/// `seq::HLMemType::getAddressTypes()` (without the floor of 1), so a
/// width-fixup may be needed at the hlmem boundary.
static SmallVector<unsigned> getDimAddrWidths(MemRefType memType) {
  SmallVector<unsigned> widths;
  for (int64_t dim : memType.getShape()) {
    unsigned w = (dim <= 1) ? 1u : llvm::Log2_64_Ceil(dim);
    widths.push_back(std::max(1u, w));
  }
  return widths;
}

/// Number of address signals for a memref's loop-module port set.
/// 0-rank memrefs collapse to 0 address ports (loads/stores still work
/// because there are no indices to drive).
static unsigned getNumAddrPorts(MemRefType memType) {
  return (unsigned)memType.getShape().size();
}

/// Resize an integer Value to a target bit-width via truncation or
/// zero-extension. Width-equal Values pass through.
static Value resizeIntTo(OpBuilder &builder, Location loc, Value v,
                         unsigned targetWidth) {
  auto srcWidth = cast<IntegerType>(v.getType()).getWidth();
  if (srcWidth == targetWidth)
    return v;
  auto targetType = IntegerType::get(builder.getContext(), targetWidth);
  if (srcWidth > targetWidth)
    return comb::ExtractOp::create(builder, loc, targetType, v, 0);
  // Zero-extend.
  auto padType = IntegerType::get(builder.getContext(), targetWidth - srcWidth);
  Value zero = hw::ConstantOp::create(builder, loc, padType, 0);
  return comb::ConcatOp::create(builder, loc, ValueRange{zero, v});
}

/// Check whether a type is a `!loopschedule.handle`. Handle-typed values are
/// scheduling metadata with no HW representation: they are not registered,
/// captured, or forwarded as module outputs.
static bool isHandleType(Type type) {
  return isa<loopschedule::HandleType>(type);
}

/// Create a zero constant of the given type.
static Value createZeroConstant(OpBuilder &builder, Location loc, Type type) {
  if (auto intType = dyn_cast<IntegerType>(type))
    return hw::ConstantOp::create(builder, loc, intType, 0);
  if (isa<IndexType>(type))
    return arith::ConstantIndexOp::create(builder, loc, 0);
  llvm_unreachable("unsupported type for zero constant");
}

/// Returns the per-op cycle latency stamped by SCFToLoopSchedule
/// (`loopschedule.cycle_latency`), defaulting to 1 if absent.
static unsigned getOpCycleLatency(Operation *op) {
  if (auto attr = op->getAttrOfType<IntegerAttr>("loopschedule.cycle_latency"))
    return (unsigned)attr.getInt();
  return 1;
}

/// Compute the latency contribution of an `at` body: the max cycle_latency
/// of any op in the body (nested loops and launches are not expected here),
/// the ops a `loopschedule.if` predicates included: the frame lasts until
/// each has its result, consumed in the frame or not, and so the op's next
/// execution comes no sooner. Returns at least 1.
static unsigned computeAtBodyLatency(Block &block) {
  unsigned maxLat = 0;
  for (Operation &op : block) {
    if (isa<LoopScheduleYieldOp, LoopScheduleIterArgUpdateOp>(op))
      continue;
    if (isa<LoopScheduleSequentialOp, LoopSchedulePipelineOp>(op))
      continue;
    if (auto ifOp = dyn_cast<LoopScheduleIfOp>(op)) {
      for (Region &region : ifOp->getRegions())
        for (Block &body : region)
          maxLat = std::max(maxLat, computeAtBodyLatency(body));
      continue;
    }
    maxLat = std::max(maxLat, getOpCycleLatency(&op));
  }
  return std::max(maxLat, 1u);
}

/// Top-level latency of a frame: max(at.offset + atBodyLatency) over the
/// frame body's `at` children. A frame with only a single `at 0` whose body
/// is all 1-cycle ops has latency 1.
static unsigned computeFrameLatency(LoopScheduleFrameOp frame) {
  unsigned maxLat = 0;
  for (auto atOp : frame.getBodyBlock().getOps<LoopScheduleAtOp>()) {
    unsigned bodyLat = computeAtBodyLatency(atOp.getBodyBlock());
    maxLat = std::max(maxLat, (unsigned)atOp.getOffset() + bodyLat);
  }
  return std::max(maxLat, 1u);
}

/// Tracks the hw.module ports for a memref function argument.
/// `addrs` carries one address Value per memref dim (empty for 0-rank).
/// One hardware port's worth of address/data/enable drives. Used both as
/// the direct fields of `MemPortMapping` (for the default port 0) and as
/// the element type of `MemPortMapping::extraPorts` (for multi-port
/// memories, ports 1..N-1).
struct PortDrives {
  Value rdData;             // input: read data from memory
  SmallVector<Value> addrs; // per-dim address outputs
  Value wrData;             // write data output
  Value wrEn;               // write enable output
  // Optional read-enable output. Set by loads whose
  // HWLoadLoweringInterface::requiresReadEnable() is true (e.g. AMC
  // ports). Null means tie-high (memref case).
  Value rdEn;
};

struct MemPortMapping {
  // Port 0's drives are held directly as fields so the bulk of the
  // existing single-port codepaths don't have to change. Additional
  // ports live in `extraPorts` (port K>0 is `extraPorts[K-1]`). This is
  // the per-port data model the multi-port emission refactor consumes;
  // today `extraPorts` is always empty because `computeNumPortsFromUsers`
  // is stubbed to 1.
  Value rdData;
  SmallVector<Value> addrs;
  Value wrData;
  Value wrEn;
  Value rdEn;
  SmallVector<PortDrives> extraPorts;
  // Memory-driven "request completed this cycle" signal. Non-null for
  // amc ports (supplied by the hw.instance's `done` output). Null for
  // memref-backed local memories — the FSM treats missing `done` as
  // tied-high (no pipeline stall contribution).
  Value done;
  // Separate write-completion pulse for read+write dynamic ports (see
  // HWPortSignals::wrDone). When non-null, `done` is read-only and store
  // expects attribute against `wrDone` instead.
  Value wrDone;
  // Memory-driven same-cycle acceptance level for dynamic ports (see
  // HWPortSignals::ready). Null ⇒ tied high (no issue backpressure).
  Value ready;
  // Memory-driven write-/read-drain levels for posted AXI faces (see
  // HWPortSignals::wrIdle/rdIdle). A fenced load ANDs `wrIdle` into its
  // rd_en (RAW); a fenced store ANDs `rdIdle` into its wr_en (WAR). Null ⇒
  // tied high (fence is a no-op for non-posted ports).
  Value rdIdle;
  Value wrIdle;
  // The read data of a dynamic port stays until its next request is taken
  // (see HWPortSignals::holdsRdData).
  bool holdsRdData = false;
};

/// Extend `mp.extraPorts` so port `k` is indexable; no-op for `k == 0`
/// (port 0 aliases the direct fields on `MemPortMapping`).
[[maybe_unused]] static void ensurePort(MemPortMapping &mp, unsigned k) {
  if (k == 0)
    return;
  while (mp.extraPorts.size() < k)
    mp.extraPorts.emplace_back();
}

/// Information about a memory-backed value (memref argument, local
/// memref.alloc, or amc.instance port) that gets threaded through loop
/// hw.modules. `isAmcPort` distinguishes memref-backed entries (whose
/// loop ports include implicit wr_data / wr_en outputs) from amc-port
/// entries (whose loop ports only include the directional signals the
/// port actually needs).
struct PortArgInfo {
  Value originalArg;
  // Unified metadata (populated for both memref and amc-port cases).
  SmallVector<int64_t> shape;
  Type elementType;
  SmallVector<unsigned> addrWidths;
  bool isRead = true;
  bool isWrite = true;
  // True iff the port exposes a `ready` acceptance level (dynamic amc
  // ports); plumbed through loop modules like `done`.
  bool hasReady = false;
  // True iff the port exposes a completion `done` / split write-completion
  // `wr_done` (rw dyn faces); plumbed through loop modules. Historically
  // `done` threading was gated on isRead, starving write-only and rw
  // ports' completion handshakes inside loop modules.
  bool hasDone = false;
  bool hasWrDone = false;
  // True iff the port exposes write-/read-drain levels (`wr_idle`/`rd_idle`,
  // posted AXI faces); plumbed through loop modules like `ready` so a fenced
  // access inside a loop can gate its rd_en/wr_en on the drain.
  bool hasRdIdle = false;
  bool hasWrIdle = false;
  bool requiresRdEn = false;
  unsigned latency = 1;
  // Number of distinct hardware ports the memory exposes. For memrefs,
  // this is derived from the oplib operator's `limit` (e.g. `mem_f_0
  // latency<1>, limit<2>` → numPorts == 2). Default 1. Amc-port entries
  // always have numPorts == 1 (the amc.instance port is its own unit).
  unsigned numPorts = 1;
  // Memref-specific.
  MemRefType memType;        // null for amc ports
  bool isLocalMem = false;   // true for memref.alloc → seq.hlmem
  // Amc-port-specific.
  bool isAmcPort = false;
};

/// Probe \p memref's memory-op users for `loopschedule.operator` and look
/// up the referenced `oplib.operator`'s declared `limit` attribute, which
/// `OperatorAllocation` emits as the memory's hardware port count.
/// Returns 1 if no binding metadata is present (single-port default).
static unsigned computeNumPortsFromUsers(Value memref) {
  // TODO(multi-port): full lookup is below but currently commented out.
  // With the lookup active, single-port AMC/CIRCT lit tests pass and the
  // top-level hw.module port list correctly doubles per-memref ports, but
  // a separate BackedgeBuilder type assertion fires somewhere in the
  // Allo end-to-end flow — an off-by-one in port-group result indexing
  // slips through that the single-port regressions don't catch. Keeping
  // stubbed until that's tracked down.
  (void)memref;
  return 1;
#if 0
  auto moduleOp = memref.getParentRegion()
                      ->getParentOfType<ModuleOp>();
  if (!moduleOp)
    return 1;
  for (Operation *user : memref.getUsers()) {
    if (!isa<loopschedule::LoopScheduleLoadOp,
              loopschedule::LoopScheduleStoreOp>(user))
      continue;
    auto attr =
        user->getAttrOfType<SymbolRefAttr>("loopschedule.operator");
    if (!attr)
      continue;
    StringRef leaf = attr.getLeafReference().getValue();
    for (auto lib : moduleOp.getOps<oplib::LibraryOp>()) {
      for (auto op : lib.getBodyBlock()->getOps<oplib::OperatorOp>()) {
        if (op.getSymName() == leaf) {
          if (auto limit = op.getLimit())
            return static_cast<unsigned>(*limit);
          return 1;
        }
      }
    }
    break;
  }
  return 1;
#endif
}

/// Read an op's `loopschedule.binding` attr, defaulting to 0 (port 0).
static unsigned getBindingPort(Operation *op) {
  if (auto attr = op->getAttrOfType<IntegerAttr>("loopschedule.binding"))
    return static_cast<unsigned>(attr.getInt());
  return 0;
}

/// Per-port read accessor for a `MemPortMapping`. Returns null pointers
/// when the requested port has not been allocated (used by merge logic
/// to default unset drives to zero).
struct PortDrivesView {
  const SmallVector<Value> *addrs = nullptr;
  Value wrData;
  Value wrEn;
  Value rdEn;
};

inline PortDrivesView portView(const MemPortMapping &mp, unsigned k) {
  PortDrivesView v;
  if (k == 0) {
    v.addrs = &mp.addrs;
    v.wrData = mp.wrData;
    v.wrEn = mp.wrEn;
    v.rdEn = mp.rdEn;
    return v;
  }
  if (mp.extraPorts.size() <= k - 1)
    return v;
  auto &p = mp.extraPorts[k - 1];
  v.addrs = &p.addrs;
  v.wrData = p.wrData;
  v.wrEn = p.wrEn;
  v.rdEn = p.rdEn;
  return v;
}

/// Pointer-bundle into a `MemPortMapping`'s drives for a specific port.
/// Port 0 aliases the direct fields; higher ports live in `extraPorts`.
/// Pointer members keep the bundle copy-/assignable.
struct PortDrivesRef {
  Value *rdData = nullptr;
  SmallVector<Value> *addrs = nullptr;
  Value *wrData = nullptr;
  Value *wrEn = nullptr;
  Value *rdEn = nullptr;
};

inline PortDrivesRef portRef(MemPortMapping &mp, unsigned k) {
  PortDrivesRef ref;
  if (k == 0) {
    ref.rdData = &mp.rdData;
    ref.addrs = &mp.addrs;
    ref.wrData = &mp.wrData;
    ref.wrEn = &mp.wrEn;
    ref.rdEn = &mp.rdEn;
    return ref;
  }
  while (mp.extraPorts.size() < k)
    mp.extraPorts.emplace_back();
  auto &p = mp.extraPorts[k - 1];
  ref.rdData = &p.rdData;
  ref.addrs = &p.addrs;
  ref.wrData = &p.wrData;
  ref.wrEn = &p.wrEn;
  ref.rdEn = &p.rdEn;
  return ref;
}

/// A memory port's address or write data: `value` where `sel` holds, else
/// `rest`. Either may be null, an accessor that does not drive it. They only
/// matter in a cycle an access enables the port, and no two of its accessors
/// enable it in one cycle (`assertOneAccessor`), so nothing defaults to zero:
/// the last accessor's value is the port's outside the others' selects, and a
/// lone accessor's is the port's outright. Only the enables are gated.
static Value selectPortDrive(OpBuilder &b, Location loc, Value sel, Value value,
                             Value rest) {
  // A drive that passes through is kept in the port maps, which resolving a
  // backedge does not rewrite, past the backedge builder that erases its
  // placeholder: hold a placeholder with an IR use (which the canonicalizer
  // removes) so that resolving it updates the drive.
  auto hold = [&](Value v) -> Value {
    auto cast = v ? v.getDefiningOp<UnrealizedConversionCastOp>()
                  : UnrealizedConversionCastOp();
    if (!cast || cast->getNumOperands() != 0)
      return v;
    return hw::WireOp::create(b, loc, v);
  };
  if (!value || value == rest)
    return hold(rest);
  if (!rest)
    return hold(value);
  return comb::MuxOp::create(b, loc, sel, value, rest);
}

/// Whether `v` is the constant false.
static bool isConstantFalse(Value v) {
  auto c = v.getDefiningOp<hw::ConstantOp>();
  return c && c.getValue().isZero();
}

/// An accessor's enables of one port (read, write; either may be null or
/// tied off) as one: null if it has neither.
static Value anyEnable(OpBuilder &b, Location loc, Value rdEn, Value wrEn) {
  if (rdEn && isConstantFalse(rdEn))
    rdEn = Value();
  if (wrEn && isConstantFalse(wrEn))
    wrEn = Value();
  if (!rdEn || !wrEn)
    return rdEn ? rdEn : wrEn;
  return comb::OrOp::create(b, loc, rdEn, wrEn, false);
}

/// Checks in simulation that two accessors of one memory port, enabling it
/// on `en` (where `qualifier` holds, if given) and `otherEn`, never do in
/// the same cycle: `selectPortDrive` selects its address and data on that.
/// Off in reset.
static void assertOneAccessor(OpBuilder &b, Location loc, Value clk, Value rst,
                              Value en, Value otherEn, Value qualifier = {}) {
  if (!en || !otherEn || isConstantFalse(en) || isConstantFalse(otherEn))
    return;
  Value both = comb::AndOp::create(b, loc, en, otherEn, false);
  if (qualifier)
    both = comb::AndOp::create(b, loc, both, qualifier, false);
  Value hwClk = isa<seq::ClockType>(clk.getType())
                    ? (Value)seq::FromClockOp::create(b, loc, clk)
                    : clk;
  verif::ClockedAssertOp::create(b, loc, comb::createOrFoldNot(b, loc, both),
                                 verif::ClockEdge::Pos, hwClk,
                                 comb::createOrFoldNot(b, loc, rst),
                                 b.getStringAttr("mem_port_one_accessor"));
}

/// Whether the module `inst` runs never accesses one of its memory ports,
/// whose enables are its results `rdEn` and `wrEn` (either may be null): it
/// ties them off. Only conclusive where every access announces itself on
/// an enable (`announcesReads`: the port has a read enable, or no reads),
/// which a local memory's reads do not.
static bool instanceNeverAccesses(hw::InstanceOp inst, hw::HWModuleOp module,
                                  Value rdEn, Value wrEn, bool announcesReads) {
  if (!module || !announcesReads || (!rdEn && !wrEn))
    return false;
  auto out = cast<hw::OutputOp>(module.getBodyBlock()->getTerminator());
  for (Value en : {rdEn, wrEn}) {
    if (!en)
      continue;
    auto result = dyn_cast<OpResult>(en);
    if (!result || result.getOwner() != inst ||
        !isConstantFalse(out.getOperand(result.getResultNumber())))
      return false;
  }
  return true;
}

/// Merges one port's drives of a launched child (a loop, in its own module
/// or inline, or a pipeline) into the frame's (`into`): the child's where
/// `sel` holds. The child's addresses and data are null where it does not
/// drive them; `into`'s addresses are sized to the memory's rank.
/// `childActive` qualifies the child's enables for the one-accessor check.
static void mergeChildPortDrives(OpBuilder &b, Location loc, Value clk,
                                 Value rst, Value sel, Value childActive,
                                 ArrayRef<Value> childAddrs, Value childRdEn,
                                 Value childWrData, Value childWrEn,
                                 PortDrivesRef into, bool hasRdEn,
                                 bool hasWrite) {
  auto orFalse = [&](Value v) {
    return v ? v : (Value)hw::ConstantOp::create(b, loc, b.getI1Type(), 0);
  };
  assertOneAccessor(b, loc, clk, rst,
                    anyEnable(b, loc, hasRdEn ? childRdEn : Value(),
                              hasWrite ? childWrEn : Value()),
                    anyEnable(b, loc, hasRdEn ? *into.rdEn : Value(),
                              hasWrite ? *into.wrEn : Value()),
                    childActive);
  for (auto [d, addr] : llvm::enumerate(*into.addrs))
    addr = selectPortDrive(
        b, loc, sel, d < childAddrs.size() ? childAddrs[d] : Value(), addr);
  if (hasRdEn)
    *into.rdEn = comb::MuxOp::create(b, loc, sel, orFalse(childRdEn),
                                     orFalse(*into.rdEn));
  if (hasWrite) {
    *into.wrData = selectPortDrive(b, loc, sel, childWrData, *into.wrData);
    *into.wrEn = comb::MuxOp::create(b, loc, sel, orFalse(childWrEn),
                                     orFalse(*into.wrEn));
  }
}

/// Build a PortArgInfo for a memref-backed value (function argument or
/// local alloc). Amc-port entries are built inline by the instance walk.
static PortArgInfo makePortArgInfoFromMemref(Value arg, MemRefType memType,
                                              bool isLocalMem) {
  PortArgInfo info;
  info.originalArg = arg;
  info.memType = memType;
  info.isLocalMem = isLocalMem;
  info.shape.assign(memType.getShape().begin(), memType.getShape().end());
  info.elementType = memType.getElementType();
  info.addrWidths = getDimAddrWidths(memType);
  info.numPorts = computeNumPortsFromUsers(arg);
  // External BRAM-style ports carry a read enable so the memory's output
  // register HOLDS the last read value between reads (like ram_1rw's
  // content_en) instead of tracking the address bus every cycle. Local
  // hlmems are internal seq.hlmem instances with no module-level port.
  info.requiresRdEn = !isLocalMem;
  return info;
}

/// Append hw.module output port declarations for a port-arg (memref or amc
/// port). Memref entries emit per-dim addresses + wr_data + wr_en
/// unconditionally (matches the legacy always-maybe-writable shape). Amc
/// entries emit only the directional signals the port actually carries:
/// addresses always; rd_en output if `requiresRdEn`; wr_data/wr_en
/// outputs only if writable.
static void appendPortOutputPorts(OpBuilder &builder, StringRef baseName,
                                   const PortArgInfo &info,
                                   SmallVectorImpl<hw::PortInfo> &ports) {
  auto *ctx = builder.getContext();
  bool isOneDim = info.addrWidths.size() == 1;
  bool multi = info.numPorts > 1;
  for (unsigned port = 0; port < info.numPorts; ++port) {
    std::string portPrefix = multi ? (baseName.str() + "_p" +
                                       std::to_string(port))
                                   : baseName.str();
    for (auto [d, w] : llvm::enumerate(info.addrWidths)) {
      std::string addrName =
          isOneDim ? portPrefix + "_addr"
                   : portPrefix + "_addr_" + std::to_string(d);
      ports.push_back({{builder.getStringAttr(addrName),
                         IntegerType::get(ctx, w),
                         hw::ModulePort::Direction::Output}});
    }
    if (info.requiresRdEn) {
      ports.push_back({{builder.getStringAttr(portPrefix + "_rd_en"),
                         builder.getI1Type(),
                         hw::ModulePort::Direction::Output}});
    }
    bool emitWrite = info.isAmcPort ? info.isWrite : true;
    if (emitWrite) {
      ports.push_back({{builder.getStringAttr(portPrefix + "_wr_data"),
                         info.elementType,
                         hw::ModulePort::Direction::Output}});
      ports.push_back({{builder.getStringAttr(portPrefix + "_wr_en"),
                         builder.getI1Type(),
                         hw::ModulePort::Direction::Output}});
    }
  }
}

/// Append hw.output values for a port-arg's output ports (addr, optional
/// rd_en, wr_data, wr_en), falling back to safe defaults when the mapping
/// is absent or incomplete. For multi-port memories, emits one full
/// signal group per port in the same order as `appendPortOutputPorts`.
static void appendPortOutputValues(OpBuilder &builder, Location loc,
                                    const PortArgInfo &info, Value memKey,
                                    DenseMap<Value, MemPortMapping> &memPortMap,
                                    SmallVectorImpl<Value> &outputs) {
  auto *ctx = builder.getContext();
  Type i1 = builder.getI1Type();
  auto it = memPortMap.find(memKey);
  bool has = it != memPortMap.end();
  bool emitWrite = info.isAmcPort ? info.isWrite : true;
  for (unsigned port = 0; port < info.numPorts; ++port) {
    PortDrivesView pv = has ? portView(it->second, port) : PortDrivesView{};
    for (auto [d, w] : llvm::enumerate(info.addrWidths)) {
      Type addrType = IntegerType::get(ctx, w);
      if (pv.addrs && d < pv.addrs->size() && (*pv.addrs)[d])
        outputs.push_back((*pv.addrs)[d]);
      else
        outputs.push_back(hw::ConstantOp::create(builder, loc, addrType, 0));
    }
    if (info.requiresRdEn) {
      if (pv.rdEn)
        outputs.push_back(pv.rdEn);
      else
        outputs.push_back(hw::ConstantOp::create(builder, loc, i1, 0));
    }
    if (emitWrite) {
      if (pv.wrData)
        outputs.push_back(pv.wrData);
      else
        outputs.push_back(
            hw::ConstantOp::create(builder, loc, info.elementType, 0));
      if (pv.wrEn)
        outputs.push_back(pv.wrEn);
      else
        outputs.push_back(hw::ConstantOp::create(builder, loc, i1, 0));
    }
  }
}

/// Is `v` (a loop result or a value forwarded through the launch/at/frame
/// yield plumbing) ever actually consumed? Values threaded through yields
/// reach consumers only via an await WITH results (handleValueMap) or the
/// enclosing terminator; a pure-ordering `loopschedule.await` (no results)
/// does not read them. Used to decide whether a loop module may cut its
/// done output through on the final advance edge: that edge is the SAME
/// posedge the loop's result registers latch, so a parent latching a value
/// derived from those results on its own advance edge would read the
/// pre-edge (stale) value — only loops whose results are dead may cut
/// through. Conservative: any unrecognized use counts as consumed.
static bool loopScheduleValueConsumed(Value v, unsigned depth = 0) {
  if (depth > 16)
    return true;
  for (OpOperand &use : v.getUses()) {
    Operation *user = use.getOwner();
    if (isa<LoopScheduleYieldOp>(user)) {
      Operation *parent = user->getParentOp();
      unsigned idx = use.getOperandNumber();
      if (auto launch = dyn_cast<LoopScheduleLaunchOp>(parent)) {
        if (loopScheduleValueConsumed(launch.getHandle(), depth + 1))
          return true;
        continue;
      }
      if (auto at = dyn_cast<LoopScheduleAtOp>(parent)) {
        if (idx < at->getNumResults() &&
            loopScheduleValueConsumed(at->getResult(idx), depth + 1))
          return true;
        continue;
      }
      if (auto frame = dyn_cast<LoopScheduleFrameOp>(parent)) {
        if (idx < frame->getNumResults() &&
            loopScheduleValueConsumed(frame->getResult(idx), depth + 1))
          return true;
        continue;
      }
      return true;
    }
    if (auto await = dyn_cast<LoopScheduleAwaitOp>(user)) {
      if (await->getNumResults() > 0)
        return true; // await-with-value delivers the results
      continue;      // pure ordering await
    }
    return true; // terminator, arith use, anything else — consumed
  }
  return false;
}

/// May this loop's FSM latch its iter_arg inits on the START edge (the
/// IDLE/DONE entry bypass) instead of one cycle later in COND? Unsafe when
/// an init is produced by an at-op in the SAME frame that launches the
/// loop and its capture register only becomes readable after the launch
/// cycle — e.g. an accumulator init loaded from memory at at-0 with the
/// launch at at-1: the capture register latches on the same posedge the
/// start pulse fires, so an entry-edge init latch would read the PREVIOUS
/// invocation's value. Such loops keep the COND entry state (one settle
/// cycle). Inits that are constants, block args, or values from earlier
/// frames are stable well before the start pulse.
static bool entryInitsReadyAtStart(LoopScheduleSequentialOp seqOp) {
  auto launch = seqOp->getParentOfType<LoopScheduleLaunchOp>();
  if (!launch)
    return true; // top-level loop: inits are function-scope values
  auto launchAt = launch->getParentOfType<LoopScheduleAtOp>();
  unsigned launchOffset = launchAt ? (unsigned)launchAt.getOffset() : 0;
  auto frame = launch->getParentOfType<LoopScheduleFrameOp>();
  if (!frame)
    return true;
  for (Value init : seqOp.getInits()) {
    Operation *def = init.getDefiningOp();
    if (!def || !frame->isAncestor(def))
      continue; // stable before the frame started
    auto defAt = dyn_cast<LoopScheduleAtOp>(def);
    if (!defAt)
      return false; // unmodeled same-frame producer — be conservative
    Value inner = defAt.getYieldOp()
                      .getOperands()[cast<OpResult>(init).getResultNumber()];
    Operation *producer = inner.getDefiningOp();
    unsigned lat = 1;
    if (producer)
      lat = isa<loopschedule::HWLoadLoweringInterface>(producer)
                ? 1
                : getOpCycleLatency(producer);
    // Capture register readable the cycle AFTER offset+latency.
    if ((unsigned)defAt.getOffset() + lat + 1 > launchOffset)
      return false;
  }
  return true;
}

/// Represents one sequential loop in the nesting tree.
///
/// A frame can contain multiple launches (e.g. doitgen's q-frame runs an
/// accumulator pipeline at at-0 and a copyback pipeline at at-1). Each
/// launch gets its own wait slot that the FSM chains: the frame cannot
/// advance until every slot's child has reported done. Slots run in
/// at-offset order within the frame.
struct LoopNode {
  LoopScheduleSequentialOp seqOp;
  std::string prefix;              // e.g., "loop0", "loop0_loop1"
  std::vector<LoopNode> children;
  SmallVector<LoopSchedulePipelineOp> pipelineChildren;
  /// Per-frame list of launch slots, in at-offset order. Each slot
  /// carries either a sequential-child index (childIdx >= 0, pipIdx ==
  /// -1) or a pipeline-child index (pipIdx >= 0, childIdx == -1), plus
  /// the at-offset (cycle within the frame) at which its child_start
  /// pulse fires.
  struct LaunchSlot {
    int childIdx = -1;
    int pipIdx = -1;
    unsigned atOffset = 0;
  };
  SmallVector<SmallVector<LaunchSlot>> frameLaunches;
  bool isLeaf() const {
    return children.empty() && pipelineChildren.empty();
  }
  bool hasChild(unsigned frameIdx) const {
    return !frameLaunches[frameIdx].empty();
  }
  unsigned numLaunches(unsigned frameIdx) const {
    return frameLaunches[frameIdx].size();
  }
};

/// The cycles of a static read of more than one, or none.
static std::optional<unsigned> slowReadLatency(Operation *op) {
  auto load = dyn_cast_or_null<HWLoadLoweringInterface>(op);
  auto access = dyn_cast_or_null<LoadInterface>(op);
  if (!load || !access || access.isDynamic() || load.getReadLatency() <= 1)
    return std::nullopt;
  return load.getReadLatency();
}

/// Compute the cycle latency of a defining op for pipelined hw lowering.
/// Prefers an explicit `loopschedule.cycle_latency` attribute, falls back
/// to the operator library's declared latency for ops tagged with
/// `loopschedule.operator = @...` (covers pipelined arith ops like
/// `i32_muli_l4` whose latency lives on the `oplib.operator` entry).
/// Returns 0 when no latency information is available.
///
/// Memory ops are excluded: their real latency is modeled by the FSM's
/// port state machine, not by the cross-stage delay-chain logic that
/// consumes this value. `OperatorAllocation` tags memory ops with
/// `loopschedule.operator` purely for the binding pass, and that operator's
/// declared latency is a hardware property, not a pipeline-stage count —
/// returning it here would insert a spurious extra register.
static unsigned
computeOpCycleLatency(Operation *def,
                      analysis::OperatorLibraryAnalysis *operatorLibrary) {
  if (!def)
    return 0;
  if (auto attr =
          def->getAttrOfType<IntegerAttr>("loopschedule.cycle_latency"))
    return (unsigned)attr.getInt();
  // The cross-stage resolver's convention is "data live during stage
  // J + latency + 1" (a latency-1 BRAM read issued at J is live at J+1,
  // like a latency-0 value's stage register). A dynamic load's expect
  // FIFO presents the data live on the consume cycle J + declared
  // latency, so report declaredLatency - 1: the consumer at the expect's
  // dest stage reads the FIFO head directly, and any later consumer gets
  // a delay register that captures the head at the consume edge.
  if (auto load = dyn_cast<LoadInterface>(def))
    if (load.isDynamic()) {
      unsigned lat = load.getLatency();
      return lat > 0 ? lat - 1 : 0;
    }
  // So does a static read's port, whatever its latency.
  if (std::optional<unsigned> latency = slowReadLatency(def))
    return *latency - 1;
  if (isa<LoopScheduleLoadOp, LoopScheduleStoreOp, LoadInterface,
          StoreInterface>(def))
    return 0;
  if (!operatorLibrary)
    return 0;
  auto operatorAttr =
      def->getAttrOfType<SymbolRefAttr>("loopschedule.operator");
  if (!operatorAttr)
    return 0;
  StringRef opName = operatorLibrary->getOperatorBySymbol(operatorAttr);
  if (opName.empty())
    return 0;
  return operatorLibrary->getOperatorLatency(opName);
}

/// Value-sensitive variant of `computeOpCycleLatency`: looks through
/// `loopschedule.if` wrappers and `arith.bitcast`s to the op that actually
/// produces the value. Predication gates side effects but adds no cycles,
/// and a bitcast is an identity here (see emitComputeOp), so an if-wrapped
/// or bitcast multi-cycle operator's result is live exactly when the bare
/// operator's would be. Without the look-through, such a latency-L result
/// reports 0 and picks up a spurious stage register on top of the
/// operator's internal pipeline, skewing every downstream consumer by one
/// cycle (first seen when loop flattening began predicating compute
/// epilogues, e.g. gesummv's `y[i] = alpha*accA + beta*accB`; a
/// floating-point operator's result always comes out of a bitcast, see
/// AMC's LegalizeFloatTypes).
static Operation *producingOp(Value v) {
  Operation *def = v.getDefiningOp();
  while (def) {
    if (auto bitcast = dyn_cast<arith::BitcastOp>(def)) {
      v = bitcast.getIn();
      def = v.getDefiningOp();
      continue;
    }
    auto ifOp = dyn_cast<LoopScheduleIfOp>(def);
    if (!ifOp)
      break;
    auto yieldOp =
        dyn_cast<LoopScheduleYieldOp>(ifOp.getBody().front().getTerminator());
    if (!yieldOp)
      return nullptr;
    unsigned idx = cast<OpResult>(v).getResultNumber();
    if (idx >= yieldOp.getNumOperands())
      return nullptr;
    v = yieldOp.getOperand(idx);
    def = v.getDefiningOp();
  }
  return def;
}

static unsigned
computeValueCycleLatency(Value v,
                         analysis::OperatorLibraryAnalysis *operatorLibrary) {
  return computeOpCycleLatency(producingOp(v), operatorLibrary);
}

/// computeValueCycleLatency for a value the pipeline stage `stage` yields:
/// a producer's latency counts only where it issues in that stage. One in
/// an earlier stage already delivered its value here: a dynamic load,
/// which inlining the launch/expect pairs leaves in its issue stage, read
/// at its expect's stage (floyd_warshall over AXI bitcast it there, and the
/// copy, taken for a 16-cycle load's issue, got no register and was read a
/// cycle late, off the next queue entry).
static unsigned
stageValueCycleLatency(Value v, Operation *stage,
                       analysis::OperatorLibraryAnalysis *operatorLibrary) {
  Operation *def = producingOp(v);
  if (!def || !stage->isAncestor(def))
    return 0;
  return computeOpCycleLatency(def, operatorLibrary);
}

/// Materializes the cross-stage delay registers needed when a value
/// produced at stage J is consumed at stage K with K > J + L + 1
/// (where L is the producing op's cycle latency). Owns the per-value
/// `delayChain` and lazily extends each chain on first use.
///
/// Both the loop-pipeline child lowering and the function-pipeline
/// driver instantiate one of these and call `resolveForStage` whenever
/// they encounter an operand that crosses stage boundaries; the only
/// per-site differences are the register-name prefix and which
/// `OpBuilder` to wire ops onto.
///
/// With `shiftEnables` (a loop pipeline), the delay registers shift with
/// the pipeline and have no reset: a delay line, which synthesis can put in
/// shift-register LUTs. Without them, each clocks on its stage's CE.
///
/// At II 1 the pipeline moves every cycle (the stall gate), and a value
/// read L cycles after its stage takes L registers. At II > 1 a register
/// only has to keep a value until the next iteration's overwrites it, II
/// cycles on: a register written in its stage's phase of the II
/// (`shiftEnables[s % II]`, the stall gate in the cycles some iteration is
/// in a stage of that phase) holds the value for the II cycles after it,
/// and each copy takes the value one II further. A value read L cycles
/// after its stage register takes ceil(L / II) registers, all on one
/// enable (Vitis's `x_reg`, `x_pp0_iter1_reg`, ... of a pipeline stage).
///
/// Only a value read past the next cycle is held, though: the registers
/// that shift every cycle and capture one wire (a memory port's read data,
/// a shared operator's output, in the stages that use it in turn) are one
/// register to synthesis, which then drops the operator's input muxes
/// between them (jacobi_2d's: +225 FFs and +101 LUTs held).
class CrossStageValueResolver {
public:
  CrossStageValueResolver(OpBuilder &builder, Location loc, Block *hwBody,
                          Value clk, Value rst,
                          ArrayRef<LoopScheduleAtOp> stages,
                          ArrayRef<Value> stageCE, IRMapping &mapping,
                          analysis::OperatorLibraryAnalysis *operatorLibrary,
                          StringRef regNamePrefix,
                          ArrayRef<Value> shiftEnables = {})
      : builder(builder), loc(loc), hwBody(hwBody), clk(clk), rst(rst),
        stages(stages), stageCE(stageCE), mapping(mapping),
        operatorLibrary(operatorLibrary), regNamePrefix(regNamePrefix.str()),
        shiftEnables(shiftEnables) {}

  /// The enable a delay register written in cycle `stage` shifts on.
  Value shiftEnable(unsigned stage) const {
    return shiftEnables[stage % shiftEnables.size()];
  }

  /// `stageResult` is a register its stage writes: `held` until the stage
  /// writes it again, II cycles on (on `shiftEnable` or the stage's CE), or
  /// else read the next cycle.
  void noteStageRegister(Value stageResult, bool held) {
    stageRegisters[stageResult] = held;
  }

  /// If `stageResult` only passes on `yielded`, a stage register of an
  /// earlier stage or a value passed on from one, it is that register's
  /// value: records it, and returns the register's stage result, which its
  /// consumers read through (SCFToLoopSchedule forwards a value through
  /// every stage up to its last use, which at II > 1 would take a register
  /// per cycle).
  Value forward(Value stageResult, Value yielded) {
    if (shiftEnables.empty())
      return Value();
    Value root = forwarded.lookup_or(yielded, yielded);
    if (!stageRegisters.count(root))
      return Value();
    forwarded[stageResult] = root;
    return root;
  }

  /// Returns the delayed copy of `origVal` to feed into `consumerStage`,
  /// or null if the consumer can read the existing stage register / op
  /// wrapper output directly. Lazily grows the per-value chain.
  Value resolveForStage(Value origVal, unsigned consumerStage) {
    origVal = forwarded.lookup_or(origVal, origVal);
    auto result = dyn_cast<OpResult>(origVal);
    if (!result)
      return Value();
    auto defStage = dyn_cast<LoopScheduleAtOp>(result.getOwner());
    if (!defStage)
      return Value();
    unsigned J = stages.size();
    for (unsigned s = 0; s < stages.size(); ++s)
      if (stages[s] == defStage) {
        J = s;
        break;
      }
    // The value is readable from the stage after readyStage, for `hold`
    // cycles: a held stage register keeps it for II, anything else (an
    // operator's output, a read port's data, a register the next cycle
    // overwrites) for one. Copy k of the chain takes it over in the last
    // of those cycles and holds it for `step` more.
    if (J == stages.size())
      return Value();
    unsigned readyStage = J + firstReadable(origVal) - 1;
    unsigned step = shiftEnables.empty() ? 1 : shiftEnables.size();
    unsigned hold = stageRegisters.lookup(origVal) ? step : 1;
    if (consumerStage <= readyStage + hold)
      return Value();
    unsigned copy = llvm::divideCeil(consumerStage - readyStage - hold, step);
    auto &chain = delayChain[origVal];
    if (chain.empty())
      chain.push_back(mapping.lookup(origVal));
    while (chain.size() <= copy) {
      unsigned ceStage = readyStage + hold + (chain.size() - 1) * step;
      if (ceStage >= stages.size())
        break;
      Value prev = chain.back();
      std::string regName = regNamePrefix + "_s" + std::to_string(ceStage) +
                            "_dly_r" + std::to_string(result.getResultNumber()) +
                            "_from_s" + std::to_string(J);
      OpBuilder::InsertionGuard g(builder);
      builder.setInsertionPointToEnd(hwBody);
      Value reg =
          !shiftEnables.empty()
              ? seq::CompRegClockEnabledOp::create(
                    builder, loc, prev, clk, shiftEnable(ceStage), regName)
              : seq::CompRegClockEnabledOp::create(
                    builder, loc, prev, clk, stageCE[ceStage], rst,
                    createZeroConstant(builder, loc, prev.getType()),
                    regName);
      chain.push_back(reg);
    }
    return chain[std::min<size_t>(copy, chain.size() - 1)];
  }

private:
  /// The first stage after its own that the at-op result `origVal` can be
  /// read in. A multi-cycle operator's result is its output, valid in the
  /// one cycle its latency L after issue (L stages on); a stage register,
  /// a read port's data or a dynamic load's queue head (whose latency is
  /// reported one short, see computeOpCycleLatency) the stage after its
  /// latency.
  unsigned firstReadable(Value origVal) const {
    auto result = dyn_cast<OpResult>(origVal);
    auto atOp = result ? dyn_cast<LoopScheduleAtOp>(result.getOwner())
                       : LoopScheduleAtOp();
    if (!atOp || result.getResultNumber() >= atOp.getYieldOp().getNumOperands())
      return 1;
    Value yielded = atOp.getYieldOp().getOperand(result.getResultNumber());
    unsigned latency = stageValueCycleLatency(yielded, atOp, operatorLibrary);
    Operation *def = producingOp(yielded);
    bool operatorOutput =
        latency > 0 && def && !isa<LoadInterface, LoopScheduleLoadOp>(def);
    return operatorOutput ? latency : latency + 1;
  }

  OpBuilder &builder;
  Location loc;
  Block *hwBody;
  Value clk;
  Value rst;
  ArrayRef<LoopScheduleAtOp> stages;
  ArrayRef<Value> stageCE;
  IRMapping &mapping;
  analysis::OperatorLibraryAnalysis *operatorLibrary;
  std::string regNamePrefix;
  ArrayRef<Value> shiftEnables;
  /// Stage results that are registers -> whether held.
  DenseMap<Value, bool> stageRegisters;
  /// Stage results that pass a stage register's value on -> its result.
  DenseMap<Value, Value> forwarded;
  DenseMap<Value, SmallVector<Value>> delayChain;
};

/// One extern operator instance shared by several scheduled ops that the
/// binding pass proved can never issue in the same cycle (same
/// `loopschedule.operator` and `loopschedule.binding`). The first user
/// creates the instance; each subsequent user rewrites the instance's
/// operand ports to `mux(userGate, userOperand, previousDrive)` and
/// narrows the CE port to the AND of the users' CEs (hw.module bodies
/// are graph regions, so the later-defined muxes may legally drive the
/// earlier instance).
struct SharedOperatorInstance {
  hw::InstanceOp instOp;
  /// Instance input index for the extern port carrying `oplib.operand j`
  /// (index j into this vector), -1 when the operator has no such port.
  SmallVector<int> operandPortForIdx;
  /// Instance input index of each `oplib.attr` or `oplib.opcode` port,
  /// with what drives it (the attribute's name, or the opcode of each op
  /// name; attrPortConstant); muxed between users like operands.
  SmallVector<std::pair<Attribute, int>> attrPorts;
  /// Instance input index of the `oplib.enable` port, -1 if none.
  int ceInputIdx = -1;
  /// Current CE drive (ANDed as users join).
  Value ce;
  /// The operator's latency.
  unsigned latency = 0;
  /// Whether a user's result is ready after its frame's last cycle.
  bool outlivesFrame = false;
  /// Once a second user joins, a `comb.and` of the users' CEs, one operand
  /// per user in the order of `anySelect`'s (a container read through its
  /// operands). Users in one stall domain (one CE) AND theirs; across
  /// domains a user's stall freezes the instance only while it has an
  /// operation in it: `inFlight[i]`, its select and that delayed through
  /// `latency` registers advancing with the instance (on `ceTap`, a
  /// one-operand `comb.and` of its final CE).
  Operation *userCEs = nullptr;
  Operation *ceTap = nullptr;
  SmallVector<Value> inFlight;
  /// Per operand index (as `operandPortForIdx`), the `comb.or` driving the
  /// port once a second user joins (null before): its first input is the
  /// first user's term, `~laterSelect & operand_0`, the others the later
  /// users' `select & operand`. State lives in ops this lowering creates and
  /// is read back through their operands, never as stored values: the
  /// lowering may still replace a gate or an operand (a backedge), which
  /// updates uses only.
  SmallVector<Operation *> operandOr;
  /// `comb.or`s of the later users' selects (null before a second user)
  /// and of all the users' (for the exclusivity check).
  Operation *laterSelect = nullptr;
  Operation *anySelect = nullptr;
  Value clk, rst;
};

/// Main pass converting LoopSchedule ops to FSM + HW.
class LoopScheduleToFSMPass
    : public circt::impl::LoopScheduleToFSMBase<LoopScheduleToFSMPass> {
  using LoopScheduleToFSMBase::LoopScheduleToFSMBase;
public:
  void runOnOperation() override;

  /// Backedge info for a local hlmem (memref.alloc → seq.hlmem). Lifted
  /// to the top of the class so member-function declarations below can
  /// reference it by name.
  struct HLMemBackedges {
    Value allocResult;          // original memref.alloc result
    SmallVector<Backedge> addrBEs; // one per memref dim (in hlmem's widths)
    Backedge wrDataBE;
    Backedge wrEnBE;
  };

private:
  LogicalResult lowerFunction(loopschedule::LoopScheduleFuncSequentialOp funcOp);
  LogicalResult lowerFunction(loopschedule::LoopScheduleFuncPipelineOp funcOp);

  /// Shared between the function-sequential and function-pipeline drivers:
  /// scan the function body, clone non-skip ops via `mapping`, lower
  /// `memref.alloc` to `seq.hlmem` with backedges, lower each
  /// `HWMemoryInstanceLoweringInterface` op, and assemble the unified
  /// `memrefArgs` (function memref args + local allocs + amc ports).
  /// `isStageOrFrameOp` decides which top-level body ops are the
  /// caller's responsibility (LoopScheduleFrameOp/Sequential/Pipeline
  /// for sequential funcs, LoopScheduleAtOp for pipelined funcs) and
  /// should not be cloned by the prelude.
  LogicalResult setupFunctionPrelude(
      Block &body, ValueRange funcArgs, OpBuilder &builder, Location loc,
      Value clk, Value rst, ModuleOp enclosingModule,
      llvm::function_ref<bool(Operation *)> isStageOrFrameOp,
      IRMapping &mapping, BackedgeBuilder &funcBB,
      DenseMap<Value, MemPortMapping> &memPortMap,
      SmallVectorImpl<HLMemBackedges> &hlmemBEs,
      loopschedule::HWMemoryLoweringState &memInstState,
      SmallVectorImpl<PortArgInfo> &memrefArgs);

  /// Shared end-of-function wiring: resolve the address / write-data /
  /// write-enable backedges left dangling by `setupFunctionPrelude` for
  /// each local hlmem and amc.instance port. Unset ports tie to safe
  /// defaults (read-enable defaults high; addr / write-data /
  /// write-enable default to zero). Mutates the backedges in `hlmemBEs`
  /// and `memInstState`, so neither is taken by const reference.
  void resolveFunctionMemoryBackedges(
      OpBuilder &builder, Location loc, Block *hwBody,
      SmallVectorImpl<HLMemBackedges> &hlmemBEs,
      loopschedule::HWMemoryLoweringState &memInstState,
      DenseMap<Value, MemPortMapping> &memPortMap);

  /// Build the nesting tree from a sequential op.
  void buildLoopTree(LoopScheduleSequentialOp seqOp, LoopNode &node,
                     const std::string &prefix, unsigned &loopCounter);

  /// Create FSM machine for a sequential loop.
  ///
  /// `waitFrameIndices` lists the frame indices whose body launches an
  /// external computation that must be waited on (a child sequential loop, a
  /// pipeline child, or any future variable-latency op). It must be sorted
  /// ascending. Each such frame gets dedicated child_start/child_done/
  /// post_active signals and inserts WAIT_<i>/POST_<i> states around
  /// FRAME_<i>. Frames not in the list are "regular" frames that drive
  /// frame_active_<i> in their FRAME_<i> state.
  ///
  /// Inputs (fixed order):
  ///   start, cond, child_done_0..C-1            (C = waitFrameIndices.size())
  ///
  /// Outputs (fixed order):
  ///   done, first_iter, iter_advance,
  ///   frame_active_0..N-1,                      (N = numFrames)
  ///   child_start_0..C-1,
  ///   post_active_0..C-1
  /// `launchStartOffsets[j] <= launchAtOffsets[j]` is the cycle where
  /// launch j's child_start actually pulses (the early-start peephole may
  /// pull a pipeline launch ahead of its scheduled at-offset); the frame's
  /// cycle-state count still covers the SCHEDULED offset so static-op
  /// issue/capture cycles are untouched.
  fsm::MachineOp createSequentialFSM(OpBuilder &builder, Location loc,
                                     StringRef fsmName, unsigned numFrames,
                                     ArrayRef<unsigned> waitFrameIndices,
                                     ArrayRef<unsigned> launchAtOffsets,
                                     ArrayRef<unsigned> launchStartOffsets,
                                     ArrayRef<unsigned> frameLatencies,
                                     bool foldLastFrame, bool condBypass,
                                     bool entryBypass,
                                     ArrayRef<bool> preArmLaunches = {});

  /// Create linear run-once FSM for sequencing top-level function frames.
  /// frameChildKind[i]: -1 = leaf, 0 = sequential child, 1 = pipeline child,
  /// -2 = stateless (an await-only frame: its ordering is already enforced
  /// by the preceding WAIT, so it gets no state — its frame_running output
  /// is declared but never driven).
  /// entryLatencies[i] is the leaf entry's frame latency: leaves with
  /// latency L > 1 hold their state for L cycles and expose per-cycle
  /// outputs appended after frame_running_*; entryCycleOutBase[i] receives
  /// each entry's base index into that region (-1 = single-cycle).
  ///
  /// entryGroup[i] identifies the frame each entry came from; entries of
  /// one group are CONCURRENT siblings (multiple launches of one frame).
  /// A group shares one FRAME/WAIT state pair: FRAME pulses every
  /// member's child_start together and WAIT holds until the group's
  /// combined done input (one FSM input per waiting group, built by the
  /// caller as the all-members-done conjunction) rises. Groups must be
  /// contiguous and ascending in entry order. Singleton groups reproduce
  /// the historical per-entry chain exactly.

  /// Structural analysis of one sequential loop level, shared by the
  /// module-outlined and (soon) inlined lowerings: everything the state
  /// graph and the wrapper need that is computable from the SCHEDULE
  /// alone, before any hardware is emitted.
  struct LoopNodeInfo {
    SmallVector<LoopScheduleFrameOp> frames;
    LoopScheduleTerminatorOp terminatorOp;
    unsigned numFrames = 0;
    /// (port, binding) pairs accessed more than once across the body.
    llvm::DenseSet<std::pair<Value, unsigned>> bodyMultiAccess;
    SmallVector<unsigned> waitFrameIndices;
    SmallVector<unsigned> launchAtOffsets;
    SmallVector<SmallVector<int>> frameWaitIdx;
    unsigned numWaits = 0;
    SmallVector<unsigned> frameLatencies;
    SmallVector<int> frameCycleOutBase;
    /// Per frame and cycle: a dynamic access may stall there (its issue
    /// cycle, its last budget cycle).
    SmallVector<SmallVector<bool>> frameCycleStall;
    unsigned totalCycleOuts = 0;
    SmallVector<unsigned> launchStartOffsets;
    SmallVector<bool> launchPreArm;
    bool foldLastFrame = false;
    bool condBypass = false;
    bool entryBypass = false;
  };

  /// Fill `info` for `node` (frames, launch slots, per-frame latencies,
  /// the early-start/pre-arm decisions, the last-frame fold and the COND
  /// bypass). Pure analysis: emits nothing.
  LogicalResult analyzeLoopNode(const LoopNode &node, LoopNodeInfo &info);

  //===------------------------------------------------------------------===//
  // One machine per function: inline sequential levels as states
  //===------------------------------------------------------------------===//

  /// A level's slice of the unified machine's interface — global argument
  /// and result indices assigned by the layout pass.
  struct LevelSlots {
    /// `cond` exists only for levels that keep a COND state
    /// (!entryBypass) — a bypass level's per-iteration decision is the
    /// registered cond_next, and its ENTRY decision is `cond_entry`:
    /// the condition evaluated over the INITS, computed once in the
    /// wrapper (launch-invariant for constant inits, so the frontier
    /// registration turns it into a flop) instead of the iter-arg-mux
    /// compare that used to close timing in every cycle's guard cone.
    int inCond = -1;
    int inCondEntry = -1;
    /// `inStall` is the stall of the states without one of their own: a
    /// frame cycle with a dynamic access has its own (`inCycleStall`, per
    /// frame and cycle, -1 for none).
    unsigned inCondNext = 0, inStall = 0;
    SmallVector<SmallVector<int>> inCycleStall;
    /// Per wait slot: machine input index of child_done, or -1 for an
    /// INLINED sequential child (its span replaces the WAIT state, so
    /// nothing consumes a done).
    SmallVector<int> inChildDone;
    unsigned outFirstIter = 0, outIterAdvance = 0;
    /// Only allocated when the level keeps a COND state (!entryBypass):
    /// high exactly in <prefix>_COND, so the wrapper can form the
    /// non-bypass exit edge (in-COND AND !cond).
    int outCondActive = -1;
    unsigned outFrameActiveBase = 0;   // numFrames consecutive slots
    unsigned outChildStartBase = 0;    // numWaits consecutive slots
    unsigned outChildActiveBase = 0;   // numWaits consecutive slots
    int outCycleBase = -1;             // totalCycleOuts consecutive slots
    SmallVector<int> outIssueArm;      // per wait slot; appended post-hoc
  };

  /// Backedges the wrapper feeds into the unified machine for one level.
  struct LevelWires {
    Backedge cond, condEntry, condNext, stall;
    SmallVector<Backedge> childDones; // per NON-inlined wait slot, in slot order
    /// Per-cycle stall inputs, (frame, cycle, input), in layout order.
    SmallVector<std::tuple<unsigned, unsigned, Backedge>> cycleStalls;
    LevelWires(Backedge c, Backedge ce, Backedge cn, Backedge st)
        : cond(c), condEntry(ce), condNext(cn), stall(st) {}
  };

  /// Recursive plan for one inlined sequential level: its structural
  /// analysis, which of its child slots inline in turn, and its machine
  /// slice. Owned per kind-0 function entry that lowers inline.
  struct LevelPlan {
    const LoopNode *node = nullptr;
    LoopNodeInfo info;
    /// Per wait slot: the child's own plan when it is an INLINED
    /// sequential child; null for pipelines and outlined children.
    SmallVector<std::unique_ptr<LevelPlan>> children;
    LevelSlots slots;
    /// The level's first_iter fsm.variable, created during machine
    /// emission.
    Value fiVar;
    /// The RESOLVED cond / cond_next values (a backedge placeholder must
    /// never gain new uses after its setValue — read these instead).
    Value resolvedCond, resolvedCondNext, resolvedCondEntry;
    std::optional<LevelWires> wires; // created by the wrapper pre-instance
  };

  /// One continuation transition to take when a level exits (its
  /// enclosing schedule's "what happens after me"). `guard` may be null
  /// (unguarded fallback); both callbacks build IR in machine scope.
  struct ExitCont {
    std::string target;
    std::function<Value(OpBuilder &, Location)> guard;
  };
  using ExitConts = SmallVector<ExitCont, 2>;

  /// Machine-emission context for the unified function machine.
  struct UnifiedFsmCtx {
    OpBuilder &fb;
    Location loc;
    fsm::MachineOp machine;
    Value trueVal, falseVal;
    unsigned numOutputs = 0;
    /// Emit one state whose output vector is all-false except the listed
    /// (slot, value) assignments; `transitions` fills the transition
    /// block.
    void emitState(StringRef name,
                   ArrayRef<std::pair<unsigned, Value>> assigns,
                   llvm::function_ref<void(Block *)> transitions);
  };

  /// Decide, per wait slot of `node`, whether the sequential child
  /// inlines (solo slot in its frame, launched at the frame's last
  /// cycle, not wrapped in loopschedule.outline) and recurse; fills
  /// `plan`. Outlined slots keep null child plans.
  LogicalResult planInlineLevel(const LoopNode &node, LevelPlan &plan);

  /// Count of sequential children that kept their own module because the
  /// one-machine form cannot express them (concurrent siblings, launches
  /// before the frame's last cycle) or an explicit loopschedule.outline
  /// asked for the boundary.
  unsigned numAutoOutlined = 0;

  /// Assign machine argument/result indices for `plan` and its inlined
  /// descendants (pre-order), appending names to the manifests.
  void layoutLevel(LevelPlan &plan, OpBuilder &b,
                   SmallVectorImpl<Attribute> &argNames,
                   SmallVectorImpl<Attribute> &resNames,
                   unsigned &numInputs, unsigned &numOutputs);

  /// Emit the entry arms for `plan` into the LAUNCHER state's transition
  /// block: with the entry bypass, straight into <prefix>_FRAME_0 on the
  /// level's cond (plus the zero-trip exit arms); without it, into
  /// <prefix>_COND. `extraGuard` (nullable) is ANDed into every arm —
  /// the launcher's own !stall when the launcher is a level frame state.
  void emitLevelEntry(UnifiedFsmCtx &ctx, LevelPlan &plan, Block *tb,
                      llvm::function_ref<Value(OpBuilder &, Location)>
                          extraGuard,
                      const ExitConts &exits);

  /// Emit the level's own states (COND / FRAME_i(_c) / WAIT_i) into the
  /// unified machine, prefixed with the node's prefix. `spanSlots` are
  /// output indices driven high in EVERY state of the level's span
  /// (ancestors' child_active and the function's frame_running).
  /// `exits` is the continuation when the level's loop condition fails.
  void emitLevelStates(UnifiedFsmCtx &ctx, LevelPlan &plan,
                       ArrayRef<unsigned> spanSlots, const ExitConts &exits);

  /// Function-level result of building the unified machine: where every
  /// function-scoped signal landed in the machine's interface.
  struct UnifiedFsmResult {
    unsigned numInputs = 0;
    unsigned numOutputs = 0;
    // outputs: done is result 0; then child_start per child index, then
    // frame_running per entry, then per-entry cycle outs, then the level
    // slices (recorded in each entry's LevelPlan).
    SmallVector<int> entryCycleOutBase;   // per entry; -1 = none
    SmallVector<int> entryIssueArmIdx;    // per entry; -1 = none
    /// Per waiting group IN GROUP ORDER: true when the machine takes a
    /// group_done input for it (skipped for a solo inlined entry). The
    /// caller mirrors this order when assembling instance inputs.
    SmallVector<bool> groupTakesDone;
  };

  /// Build the ONE machine for the function: the run-once group walk of
  /// createFunctionFSM plus, for each solo kind-0 entry with a plan in
  /// `entryPlans`, the entry's whole loop nest embedded as states. Level
  /// input backedge wiring is the caller's job (order: start, group
  /// dones, then each inlined entry's levels pre-order: cond, cond_next,
  /// child_done per non-inlined slot, stall).
  fsm::MachineOp createUnifiedFSM(
      OpBuilder &builder, Location loc, StringRef fsmName,
      ArrayRef<int> frameChildKind, ArrayRef<unsigned> entryLatencies,
      ArrayRef<unsigned> entryGroup,
      MutableArrayRef<std::unique_ptr<LevelPlan>> entryPlans,
      ArrayRef<bool> preArmEntries, UnifiedFsmResult &out);

  /// Signals one inlined level's wrapper logic reads off the unified
  /// machine instance (its LevelSlots resolved against the instance),
  /// plus the level's input backedges to resolve.
  struct LevelSignals {
    Value firstIter, iterAdvance;
    Value condActive;                  // null when entryBypass
    SmallVector<Value> frameActives;
    SmallVector<Value> childStarts;
    SmallVector<Value> childActives;
    SmallVector<SmallVector<Value>> frameCycleGates; // per frame
    SmallVector<Value> issueArms;      // per wait slot (null when none)
    LevelWires *wires = nullptr;
    /// Launcher-state decode: the gate of the parent state that hosts
    /// this level's entry (used for the zero-trip advance term).
    Value launcherGate;
  };

  /// Everything the level-body lowering needs from its host, module or
  /// inline. The signal values are the host machine's outputs for this
  /// level; the backedges are the machine inputs the body resolves.
  struct LevelEnv {
    OpBuilder &hw;           // hardware emission builder (module body)
    OpBuilder &builder;      // module-scope builder (child module creation)
    mlir::MLIRContext *ctx;
    Type i1;
    Location loc;
    Block *hwBody;
    ModuleOp moduleOp;
    loopschedule::LoopScheduleFuncSequentialOp funcOp;
    ArrayRef<PortArgInfo> memrefArgs;
    IRMapping &localMapping;
    DenseMap<Value, MemPortMapping> &localMemPorts;
    BackedgeBuilder &bb;
    Value clk, rst;
    Backedge condBE, condNextBE, stallBE;
    MutableArrayRef<Backedge> childDoneBEs;
    /// Inline bypass levels only: the machine's cond_entry input — the
    /// condition over the INITS, resolved by the body (null on the
    /// module path, whose machine keeps the plain cond entry).
    Backedge *condEntryBE = nullptr;
    /// Inline levels only: the machine's per-cycle stall inputs, (frame,
    /// cycle, input), resolved by the body; `stallBE` is then the stall of
    /// every other state. Null on the module path, whose machine takes the
    /// level's whole stall.
    SmallVectorImpl<std::tuple<unsigned, unsigned, Backedge>> *cycleStallBEs =
        nullptr;
    Value fsmFirstIter, fsmIterAdvance;
    SmallVector<Value> fsmFrameActives, fsmChildStarts, fsmChildActives,
        fsmPostActives;
    SmallVector<SmallVector<Value>> fsmFrameCycleGates;
    SmallVector<Value> fsmIssueArms;
    /// Inline hosting only: the level's plan (whose children may inline
    /// in turn) and the unified machine instance. Null/empty on the
    /// module path.
    LevelPlan *plan = nullptr;
    fsm::HWInstanceOp unifiedInst;
    /// Filled by lowerLoopLevelBody: the values the cond / cond_next
    /// backedges resolved to. A placeholder must never gain uses after
    /// its setValue — hosts read these instead.
    Value resolvedCond, resolvedCondNext;
  };

  /// The wrapper half of a level's lowering, shared by the module path
  /// and the inline path: iter-arg registers, frame bodies, per-frame
  /// port merge, cond/cond_next/stall resolution. On return
  /// `localMemPorts` holds the level's merged port drives,
  /// `resultValues` the loop results (registers where possible),
  /// `resultCombs` their combinational aliases (valid on the advance
  /// edge — what a same-edge consumer must read), and
  /// `iterAdvanceEdge` the per-trip advance edge.
  /// Register the LAUNCH-INVARIANT frontier of a condition cone. Ops
  /// whose operands transitively reach only the function's scalar
  /// inputs (`roots`) and constants are stable for the whole
  /// transaction; where such a stable subtree of nontrivial depth meets
  /// a non-stable consumer inside `v`'s cone, a free-running register
  /// is inserted and the cone's uses are rewritten to read it. Uses
  /// OUTSIDE the cone are untouched.
  ///
  /// ZERO-LATENCY ARGUMENT: the register is free-running over
  /// transaction-stable inputs — its D is valid during the start cycle
  /// and its Q from the next cycle; the earliest consumer of any
  /// condition is a FRAME-state transition guard, at least one full
  /// cycle after start (IDLE's only exit is the start arc, and DONE has
  /// no start arc, so back-to-back invocations keep the window). No
  /// enable, no state, no schedule interaction — cycle counts cannot
  /// move; the 84-config bit-exactness gate is the proof.
  void registerLaunchInvariantFrontier(Value v, OpBuilder &hw, Block *hwBody,
                                       Value clk, Value rst,
                                       const llvm::DenseSet<Value> &roots,
                                       StringRef pfx,
                                       DenseMap<Value, Value> &regCache,
                                       unsigned &regCounter);

  LogicalResult lowerLoopLevelBody(const LoopNode &node,
                                   LoopNodeInfo &info, LevelEnv &env,
                                   SmallVectorImpl<Value> &resultValues,
                                   SmallVectorImpl<Value> &resultCombs,
                                   Value &iterAdvanceEdgeOut);

  /// Lower one inlined level's hardware into the FUNCTION module: iter
  /// arg registers, per-frame lowering, port-merge contribution, stall
  /// resolution — the wrapper half of what lowerLoopNodeAsModule does,
  /// re-hosted. Returns (via `exitEdge`) the one-cycle edge on which the
  /// level exits for good — what a parent consumes as its advance/done
  /// term.
  LogicalResult lowerInlineLoopLevel(
      LevelPlan &plan, fsm::HWInstanceOp fsmInst, OpBuilder &builder,
      Location loc, Block *hwBody, Value clk, Value rst,
      loopschedule::LoopScheduleFuncSequentialOp funcOp,
      ArrayRef<PortArgInfo> memrefArgs, IRMapping &mapping,
      DenseMap<Value, MemPortMapping> &callerMemPorts,
      DenseMap<Value, MemPortMapping> &portContribution,
      SmallVectorImpl<Value> &resultValues,
      SmallVectorImpl<Value> &resultCombs, Value &spanActive,
      Value &exitEdge);

  /// Recursively lower a loop node as its own hw.module.
  /// Creates the module and populates outModule. capturedVals are the
  /// external values the caller must wire as inputs when instantiating.
  LogicalResult lowerLoopNodeAsModule(
      const LoopNode &node, OpBuilder &builder, Location loc,
      loopschedule::LoopScheduleFuncSequentialOp funcOp, ArrayRef<PortArgInfo> memrefArgs,
      IRMapping &parentMapping,
      hw::HWModuleOp &outModule,
      SmallVectorImpl<Value> &capturedVals);

  /// Lower a frame body, gating store wrEn with the per-issue-cycle active
  /// signal. `cycleGates[c]` is the i1 high in cycle `c` of the enclosing
  /// frame. For single-cycle frames the array has one entry equal to the
  /// frame's overall active signal.
  LogicalResult lowerFrameBody(Block *frameBody, OpBuilder &builder,
                               IRMapping &mapping,
                               ArrayRef<Value> cycleGates,
                               DenseMap<Value, MemPortMapping> &memPorts,
                               ModuleOp moduleOp, Value clk, Value rst,
                               struct SeqDynCtx *seqDyn = nullptr,
                               struct SeqPortMuxCtx *seqMux = nullptr,
                               Value opCE = {});

  /// Materialize a single compute op via the operator-library dispatch.
  /// Used by every internal cloning site that previously called
  /// `builder.clone(op, mapping)` for arith ops. `op` is the original op
  /// (not yet cloned). On success, populates `mapping` for the original
  /// op's results.
  /// `outlivesFrame`: `op` is in a frame and its result is ready after the
  /// frame's last cycle (in flight while later frames, or the children it
  /// launched, run).
  LogicalResult emitComputeOp(Operation *op, OpBuilder &builder,
                              IRMapping &mapping, ModuleOp moduleOp,
                              Value clk, Value rst, Value opCE = {},
                              Value shareGate = {}, Value selectGate = {},
                              bool outlivesFrame = false);

  /// `lowerAtBody` is a method (not a free function) so it can access
  /// `operatorLibrary` and `instanceUniquer` directly.
  LogicalResult lowerAtBody(Block *body, OpBuilder &builder,
                            IRMapping &mapping, ArrayRef<Value> cycleGates,
                            unsigned baseCycle,
                            DenseMap<Value, MemPortMapping> &memPorts,
                            ModuleOp moduleOp, Value clk, Value rst,
                            struct SeqDynCtx *seqDyn = nullptr,
                            struct SeqPortMuxCtx *seqMux = nullptr,
                            Value opCE = {});

  /// Lower a pipeline as a child of a sequential loop (no FSM needed).
  /// With `allowPreArm`, the pipeline MAY (subject to its own per-arg
  /// analysis) pre-arm its iter-arg registers at the previous
  /// invocation's drain edge and issue its first datapath cycle in the
  /// launch cycle itself, saving one cycle per invocation. The caller
  /// vouches for the frame-level timing (body-operand readiness, port
  /// disjointness, no dynamic accesses in the frame); this function owns
  /// the argument mechanics and falls back to the historical launch-edge
  /// behavior when any argument cannot pre-arm.
  LogicalResult lowerPipelineChild(LoopSchedulePipelineOp pipOp,
                                   OpBuilder &builder, Location loc,
                                   Block *hwBody, IRMapping &mapping,
                                   Value clk, Value rst, Value startSignal,
                                   StringRef namePrefix, Value &doneSignal,
                                   DenseMap<Value, MemPortMapping> &memPorts,
                                   ArrayRef<PortArgInfo> memrefArgs,
                                   bool allowPreArm = false,
                                   Value preArmIssue = Value(),
                                   const llvm::DenseSet<Value>
                                       *launchStableRoots = nullptr);

  /// Map from original func memref args to their hw.module port values.
  DenseMap<Value, MemPortMapping> memPortMap;

  /// Pipelines that pre-armed their iter-args at the drain edge and issue
  /// in the launch cycle (gap-9 inline half). Lets the benchmark battery
  /// assert the eligible set without reading RTL.
  unsigned numPreArmedPipelines = 0;

  /// Whether the function being lowered touches any variable-latency
  /// (dynamic) port anywhere — an AXI adapter, a dram engine. Pre-arming
  /// is refused for the WHOLE function in that case: its frequency was
  /// only measured on the BRAM population, and the campaign's byte-diff
  /// discipline keeps every AXI netlist frozen (an AXI kernel's local-
  /// buffer pipelines would otherwise be eligible — doitgen/conv1d_buf/
  /// outer_product reached exactly that way). Set at `lowerFunction`
  /// entry on the sequential path, the only path that consults it.
  bool funcHasDynAccess = false;

  /// Per-function operator library analysis. Bound for the duration of
  /// `lowerFunction`. Compute ops in leaf bodies are required to carry a
  /// `loopschedule.operator` attribute and are materialized by consulting
  /// this analysis. A raw pointer is used so the pass class stays
  /// copyable, as MLIR's pass manager expects.
  analysis::OperatorLibraryAnalysis *operatorLibrary = nullptr;

  /// Counter map keyed by operator name; used to uniquify `hw.instance`
  /// sym_names emitted by the operator-library dispatch helpers. Reset per
  /// `hw.module` we generate.
  llvm::StringMap<unsigned> instanceUniquer;

  /// Names the capture registers of lowerFrameBody.
  unsigned frameHoldCounter = 0;

  /// Extern operator instances shared by binding id within the hw.module
  /// currently being generated (reset alongside `instanceUniquer`). Ops
  /// stamped with the same (operator, `loopschedule.binding`) pair by the
  /// binding pass reuse one instance: each joining user's operands are
  /// muxed in under its activation gate, and the clock-enable narrows to
  /// the AND of the users' CEs. The AND is sound because every stall term
  /// in a module is gated on its own frame/stage being active, so a
  /// non-owning user's CE reads idle-high — and cross-frame users are
  /// separated by full pipeline drains (frame WAIT semantics), so at most
  /// one user ever has values in flight.
  llvm::DenseMap<std::pair<mlir::StringAttr, int64_t>, SharedOperatorInstance>
      sharedOperators;
};

//===----------------------------------------------------------------------===//
// Load/store helpers
//===----------------------------------------------------------------------===//

static bool isSeqDynAccess(Operation *op);
static bool capturesLogic(Value atResult,
                          analysis::OperatorLibraryAnalysis *operatorLibrary);

/// Context for lowering sequential frames that contain MORE THAN ONE static
/// access to the same memory port. The frame's accesses share one set of
/// address/write-data/write-enable slots in `MemPortMapping`; without this
/// context each access overwrites the previous one's drives (last writer
/// wins), so only the final access's address ever reaches the port and every
/// load result aliases the raw `rd_data` wire (caught by the fib kernel:
/// `A[i] = A[i-1] + A[i-2]` silently dropped all loop stores). With the
/// context, each access on a contended port muxes its drives in under its
/// own issue-cycle gate, write enables OR together, and each load's result
/// is captured into a register at its data-valid cycle (with a live-cycle
/// bypass) so later-cycle consumers read the held value.
///
/// Ports with a single static access are intentionally left on the direct
/// drive path: their address is stable for the whole frame, the raw
/// `rd_data` mapping is correct, and the generated HW stays identical to
/// what this pass emitted before the context existed.
struct SeqPortMuxCtx {
  /// (memory value, binding port) pairs with >1 static access in the frame.
  llvm::DenseSet<std::pair<Value, unsigned>> multi;
  /// Memories whose rd_data wire is registered: their data is valid the
  /// cycle AFTER issue. Under the BRAM-port contract this is every memory
  /// — local seq.hlmem and amc instance rams by construction, external
  /// memref ports because they present latency-1 registered reads (the
  /// testbench models them the same way). The set exists so a future
  /// combinational-read port kind can opt out.
  llvm::DenseSet<Value> registeredMems;
  /// Per-cycle gates of the enclosing frame (frame_cycle_<i>_<c>).
  ArrayRef<Value> cycleGates;
  /// Issue cycle of the access currently being lowered (set by the caller
  /// before each handleHWLoad/handleHWStore call).
  unsigned cycle = 0;
  Value clk;
  Value rst;
  std::string regPrefix;
  unsigned counter = 0;
};

/// Populate `multi` with the (memory value, binding port) pairs that have
/// more than one static (fixed-latency) access in `frameBody`. Dynamic
/// accesses go through the SeqDynCtx handshake path (which already
/// OR-accumulates its drives) and launched children lower in their own
/// modules, so both are excluded.
static void collectFrameAccessCounts(
    Block &frameBody,
    llvm::DenseMap<std::pair<Value, unsigned>, unsigned> &counts) {
  frameBody.walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
    if (isa<LoopScheduleLaunchOp, LoopScheduleSequentialOp,
            LoopSchedulePipelineOp>(op))
      return WalkResult::skip();
    if (isSeqDynAccess(op))
      return WalkResult::advance();
    if (auto loadOp = dyn_cast<loopschedule::HWLoadLoweringInterface>(op))
      ++counts[{loadOp.getMemoryValue(), getBindingPort(loadOp)}];
    else if (auto storeOp =
                 dyn_cast<loopschedule::HWStoreLoweringInterface>(op))
      ++counts[{storeOp.getMemoryValue(), getBindingPort(storeOp)}];
    return WalkResult::advance();
  });
}


/// Lower any `HWLoadLoweringInterface` op: drive the read addresses on
/// the memory port mapping (port selected by `loopschedule.binding`,
/// default 0) and map the load result to the port's read data.
static LogicalResult
handleHWLoad(loopschedule::HWLoadLoweringInterface loadOp, OpBuilder &builder,
             IRMapping &mapping,
             DenseMap<Value, MemPortMapping> &memPorts,
             Value rdEnGate = nullptr, SeqPortMuxCtx *seqMux = nullptr) {
  Location loc = loadOp->getLoc();
  SmallVector<unsigned> widths = loadOp.getAddrWidths();
  unsigned port = getBindingPort(loadOp);
  auto it = memPorts.find(loadOp.getMemoryValue());
  if (it == memPorts.end())
    return loadOp->emitError("unmapped memory");
  PortDrivesRef pref = portRef(it->second, port);
  if (loadOp.getIndices().size() != widths.size())
    return loadOp->emitError("memory access index count (")
           << loadOp.getIndices().size() << ") does not match memory rank ("
           << widths.size() << ")";
  bool contended =
      seqMux && seqMux->multi.contains({loadOp.getMemoryValue(), port});
  if (contended && slowReadLatency(loadOp))
    return loadOp->emitError("a static read takes one cycle where others are at "
                             "its port, and not ")
           << loadOp.getReadLatency();
  assert((!contended || rdEnGate) &&
         "contended-port load lowering requires the issue-cycle gate");
  pref.addrs->resize(widths.size());
  if (contended)
    assertOneAccessor(builder, loc, seqMux->clk, seqMux->rst, rdEnGate,
                      anyEnable(builder, loc, *pref.rdEn, *pref.wrEn));
  for (auto [d, idx] : llvm::enumerate(loadOp.getIndices())) {
    Value addr = mapping.lookup(idx);
    addr = resizeIntTo(builder, loc, addr, widths[d]);
    if (contended)
      addr = selectPortDrive(builder, loc, rdEnGate, addr, (*pref.addrs)[d]);
    (*pref.addrs)[d] = addr;
  }
  // Drive the port's read enable with this load's issue gate. AMC ports
  // require it (assert below); memref ports use it for the BRAM-port
  // hold contract (emitted only when the port declares requiresRdEn —
  // local hlmem entries simply ignore the slot).
  assert((rdEnGate || !loadOp.requiresReadEnable()) &&
         "HW load requires an explicit read-enable gate");
  if (rdEnGate) {
    // NB: no RAW fence here (the sequential path folds the drain into `ready`
    // in lowerSeqDynAccess). Gating a pipelined load's rd_en on wr_idle
    // self-deadlocks: the stall freezes the whole pipeline, including the store
    // whose drain would raise wr_idle. A pipelined intra-loop AXI RAW is left
    // to program order / the engine committing at the W beat; a completion-
    // based fence would be needed to make it robust to a reordering slave.
    *pref.rdEn = (contended && *pref.rdEn)
                     ? (Value)comb::OrOp::create(builder, loc, *pref.rdEn,
                                                 rdEnGate)
                     : rdEnGate;
  }
  // On a contended port the raw rd_data wire only carries this load's data
  // during its data-valid cycle — afterwards the port serves the frame's
  // next access. Capture the data into a register on the valid cycle and
  // hand consumers a live-cycle bypass mux.
  if (contended) {
    unsigned wireLatency =
        seqMux->registeredMems.contains(loadOp.getMemoryValue()) ? 1 : 0;
    unsigned dataCycle = seqMux->cycle + wireLatency;
    Value liveGate;
    if (dataCycle < seqMux->cycleGates.size()) {
      liveGate = seqMux->cycleGates[dataCycle];
    } else {
      // The data-valid cycle falls past the enclosing frame's last cycle
      // (a registered read issued on the frame's final cycle): the FSM has
      // already advanced, but the BRAM holds this read's data until the
      // port's NEXT enabled read commits — which is at least one cycle
      // after any subsequent issue. A one-cycle-delayed copy of the ISSUE
      // gate therefore fires exactly within the data-valid window,
      // regardless of which frame the FSM is in by then. Falling through
      // to the raw rd_data wire here would silently hand cross-frame
      // consumers a later access's data.
      Value issueGate = seqMux->cycleGates[seqMux->cycle];
      Value zero1 =
          hw::ConstantOp::create(builder, loc, builder.getI1Type(), 0);
      auto gateName = builder.getStringAttr(
          seqMux->regPrefix + "_ldcapgate_" + std::to_string(seqMux->counter));
      liveGate = seq::CompRegOp::create(builder, loc, issueGate, seqMux->clk,
                                        seqMux->rst, zero1, gateName);
    }
    Value resetVal = createZeroConstant(builder, loc, pref.rdData->getType());
    auto regName = builder.getStringAttr(
        seqMux->regPrefix + "_ldcap_" + std::to_string(seqMux->counter++));
    Value captured = seq::CompRegClockEnabledOp::create(
        builder, loc, *pref.rdData, seqMux->clk, liveGate, seqMux->rst,
        resetVal, regName);
    mapping.map(loadOp.getResult(),
                comb::MuxOp::create(builder, loc, liveGate, *pref.rdData,
                                    captured));
    return success();
  }
  mapping.map(loadOp.getResult(), *pref.rdData);
  return success();
}

/// A static read of two cycles in what stalls. The memory does not
/// stall: it answers two cycles after it is asked, and its answer stays until the
/// next one. As a pipeline stops there may be one more on its way, so the one
/// that is there then is kept until it goes on. (A read of one cycle
/// has its answer stay: none is asked for in a cycle that stalls.) `stalled` is
/// `stall` a cycle later, and made for the pipeline's first such read.
static Value keepWhileStalled(OpBuilder &b, Location loc, Value answer,
                              Value stall, Value &stalled, Value clk, Value rst,
                              const Twine &name, const Twine &prefix) {
  if (!stalled)
    stalled = seq::CompRegOp::create(
        b, loc, stall, clk, rst,
        hw::ConstantOp::create(b, loc, b.getI1Type(), 0),
        b.getStringAttr(prefix + "_stalled"));
  Value stops = comb::AndOp::create(b, loc, stall,
                                    comb::createOrFoldNot(b, loc, stalled));
  Value kept = seq::CompRegClockEnabledOp::create(
      b, loc, answer, clk, stops, b.getStringAttr(name + "_kept"));
  return comb::MuxOp::create(b, loc, stalled, kept, answer);
}

/// The same for one in a frame, of which another access at the RAM's port may ask
/// a cycle later: if the frame has anything to wait for, which `notStall` says.
static LogicalResult keepSlowRead(HWLoadLoweringInterface loadOp, OpBuilder &b,
                                  IRMapping &mapping, Value notStall, Value clk,
                                  Value rst, const Twine &name) {
  if (!slowReadLatency(loadOp))
    return success();
  if (loadOp.getReadLatency() > 2)
    return loadOp->emitError("a static read takes at most 2 cycles, and not ")
           << loadOp.getReadLatency();
  auto frame = loadOp->getParentOfType<LoopScheduleFrameOp>();
  bool mayStall = false;
  if (frame && notStall)
    frame.walk([&](Operation *op) { mayStall |= isSeqDynAccess(op); });
  if (!mayStall)
    return success();
  Location loc = loadOp->getLoc();
  Value stalled;
  mapping.map(loadOp.getResult(),
              keepWhileStalled(b, loc, mapping.lookup(loadOp.getResult()),
                               comb::createOrFoldNot(b, loc, notStall), stalled,
                               clk, rst, name, name));
  return success();
}

/// Lower any `HWStoreLoweringInterface` op: drive the addresses, write
/// data, and write enable (gated by `wrEnGate`) on the bound port.
static LogicalResult
handleHWStore(loopschedule::HWStoreLoweringInterface storeOp,
               OpBuilder &builder, IRMapping &mapping, Value wrEnGate,
               DenseMap<Value, MemPortMapping> &memPorts,
               SeqPortMuxCtx *seqMux = nullptr) {
  assert(wrEnGate && "handleHWStore requires a wrEnGate");
  Location loc = storeOp->getLoc();
  SmallVector<unsigned> widths = storeOp.getAddrWidths();
  unsigned port = getBindingPort(storeOp);
  auto it = memPorts.find(storeOp.getMemoryValue());
  if (it == memPorts.end())
    return storeOp->emitError("unmapped memory");
  PortDrivesRef pref = portRef(it->second, port);
  if (storeOp.getIndices().size() != widths.size())
    return storeOp->emitError("memory access index count (")
           << storeOp.getIndices().size() << ") does not match memory rank ("
           << widths.size() << ")";
  bool contended =
      seqMux && seqMux->multi.contains({storeOp.getMemoryValue(), port});
  pref.addrs->resize(widths.size());
  if (contended)
    assertOneAccessor(builder, loc, seqMux->clk, seqMux->rst, wrEnGate,
                      anyEnable(builder, loc, *pref.rdEn, *pref.wrEn));
  for (auto [d, idx] : llvm::enumerate(storeOp.getIndices())) {
    Value addr = mapping.lookup(idx);
    addr = resizeIntTo(builder, loc, addr, widths[d]);
    if (contended)
      addr = selectPortDrive(builder, loc, wrEnGate, addr, (*pref.addrs)[d]);
    (*pref.addrs)[d] = addr;
  }
  Value wrData = mapping.lookup(storeOp.getValueToStore());
  if (contended)
    wrData = selectPortDrive(builder, loc, wrEnGate, wrData, *pref.wrData);
  *pref.wrData = wrData;
  // NB: no WAR fence here. Unlike the sequential path (lowerSeqDynAccess),
  // gating a store's wr_en on rd_idle in a PIPELINE deadlocks an rw port: the
  // store would wait for all reads to drain while a RAW-fenced load waits for
  // this store to drain — a cross-direction cycle the overlapping schedule
  // cannot break. WAR on a pipelined AXI port instead relies on program order
  // (the earlier load's AR issues before this store's AW). The RAW fence in
  // handleHWLoad is deadlock-free because writes drain autonomously.
  *pref.wrEn = (contended && *pref.wrEn)
                   ? (Value)comb::OrOp::create(builder, loc, *pref.wrEn,
                                               wrEnGate)
                   : wrEnGate;
  return success();
}

//===----------------------------------------------------------------------===//
// Sequential-frame dynamic-access handshake
//===----------------------------------------------------------------------===//

/// Context for lowering BARE dynamic accesses (variable-latency AMC dyn
/// ports) inside sequential frames. The sequential FSM historically treated
/// them as fixed-latency ops — enables gated only on frame-cycle pulses and
/// unconditional state advance — which silently drops requests when the
/// port's `ready` is low and samples data before `done`. With this context,
/// each dynamic access gets a one-shot ready-gated issue and the FSM stalls
/// (via the collected `stallTerms`, OR-reduced into the sequential FSM's
/// `stall` input) until the access's completion pulse arrives. Null where
/// bare dynamic accesses are unsupported (function-level frames), in which
/// case they are a pass error.
struct SeqDynCtx {
  Value clk;
  Value rst;
  Block *hwBody;               // insertion anchor for latches/registers
  BackedgeBuilder *bb;
  ArrayRef<Value> cycleGates;  // enclosing frame's per-cycle gates
  Value frameActive;           // enclosing frame's active level (latch reset)
  /// Each stall term with the frame-cycle gate it is ANDed with (null when
  /// it is not one of `cycleGates`): the level stalls each cycle on that
  /// cycle's terms alone.
  SmallVectorImpl<std::pair<Value, Value>> *stallTerms;
  std::string namePrefix;
  unsigned *counter;           // unique naming across accesses
  // Iteration-advance edge (iter_advance & !stall, may be null). With the
  // COND bypass the FSM loops from the last frame state straight back into
  // FRAME_0, so frameActive never drops between iterations — the one-shot
  // accepted/seen latches must ALSO clear on this edge or iteration N+1's
  // accesses would see themselves as already issued/completed.
  Value advanceEdge;
  // Per-port "previous read's registered `seen`" for THIS frame (null ⇒ no
  // chaining). Multi-outstanding reads on one dyn port share the port's
  // `done` pulse; to attribute each pulse to the right read (responses are
  // in issue order on a single-ID master) a read may only capture once the
  // previous read on its port has been seen. Keyed by the port value; reset
  // per frame because the `seen` latches reset when the frame deactivates.
  llvm::DenseMap<mlir::Value, mlir::Value> *prevReadSeen = nullptr;
  // Each FWFT stream pop's capture register, by the pop's result (null ⇒
  // not collected). The pop's result is the live beat in its own cycle
  // (`issue ? rd_data : cap`); a consumer in a later cycle reads the
  // register itself, which the frame lowering hands it from the cycle after
  // the pop, as it does any at-result's capture.
  llvm::DenseMap<mlir::Value, mlir::Value> *fwftCaps = nullptr;
  // The clock enable of an op issued in cycle `issue` of the frame whose
  // result is ready `latency` cycles later, in the frame: it freezes only
  // while the frame stalls in one of those cycles (null: the caller's
  // whole-level enable).
  std::function<Value(unsigned issue, unsigned latency)> windowCE;
};

/// Lower one bare dynamic load/store in a sequential frame with a full
/// ready/done handshake. Sequential steps serialize, so at most one access
/// per port is in flight: the pipeline's per-expect counters/FIFOs collapse
/// to one accepted-latch, one done-latch, and (for loads) one data-capture
/// register per access.
///
/// Semantics (budget = the op's scheduled cycle_latency, a MINIMUM):
///   - issue: the enable pulses only on `gate & ready & !accepted`; the FSM
///     stalls at the issue state while `!accepted & !ready` (no drops).
///     The accepted-latch makes the issue one-shot even while the state is
///     held by an unrelated stall.
///   - completion: the FSM stalls at the access's LAST budget state until
///     the port's completion pulse has been seen (done for loads; wr_done
///     when the rw face splits it, else done for stores). An on-time pulse
///     bypasses the stall (zero overhead for fixed-latency-like behavior).
///   - data: rd_data is captured on the completion pulse; consumers (which
///     execute at states after the last budget state) read the register.
///
/// `predicate` is non-null when the access sits inside a `loopschedule.if`,
/// i.e. when it may decide not to issue at all on a given iteration. Nothing
/// downstream of a request that was never made will ever pulse, so every
/// wait below has to be conditioned on the request having actually been made
/// — see `issued`.
///
/// `cycleGate` is the frame-cycle gate `gate` is built on (null when it is
/// not one of the frame's cycle gates): the ready stall is that cycle's.
static LogicalResult
lowerSeqDynAccess(Operation *op, OpBuilder &builder, IRMapping &mapping,
                  DenseMap<Value, MemPortMapping> &memPorts, Value gate,
                  Value cycleGate, unsigned atOffset, SeqDynCtx *seqDyn,
                  Value predicate = Value()) {
  if (!seqDyn)
    return op->emitError(
        "dynamic memory accesses outside loops are not yet supported by the "
        "sequential FSM lowering; place the access in a loop (or pipeline "
        "the enclosing loop)");

  auto loadOp = dyn_cast<loopschedule::HWLoadLoweringInterface>(op);
  auto storeOp = dyn_cast<loopschedule::HWStoreLoweringInterface>(op);
  Value memVal = loadOp ? loadOp.getMemoryValue() : storeOp.getMemoryValue();
  auto it = memPorts.find(memVal);
  if (it == memPorts.end())
    return op->emitError("unmapped memory");
  MemPortMapping &mp = it->second;

  Location loc = op->getLoc();
  auto i1 = builder.getI1Type();
  OpBuilder hb(builder.getContext());
  hb.setInsertionPointToEnd(seqDyn->hwBody);
  Value zero = hw::ConstantOp::create(hb, loc, i1, 0);

  unsigned lat = getOpCycleLatency(op);
  unsigned lastC = atOffset + (lat > 0 ? lat - 1 : 0);
  if (lastC >= seqDyn->cycleGates.size())
    lastC = seqDyn->cycleGates.size() - 1;
  Value lastGate = seqDyn->cycleGates[lastC];

  Value ready = mp.ready; // null => tied high (no backpressure)
  // RAW/WAR fence: a fenced access may not issue until the opposite
  // direction's drain is idle (a load waits for wr_idle, a store for
  // rd_idle). Folding the drain into `ready` reuses the one-shot-issue /
  // ready-stall machinery below, so completion accounting stays exact. Null
  // drain (non-posted port) leaves it a no-op. A fence may NAME its drain
  // (`fence = "wr_idle"`) for an op whose data moves the other way than its
  // port protocol: a stream read REQUEST is a posted store on its request
  // channel, and the reads it starts wait for the write drain.
  if (Attribute fence = op->getAttr("fence")) {
    Value drain = loadOp ? mp.wrIdle : mp.rdIdle;
    if (auto named = dyn_cast<StringAttr>(fence))
      drain = named.getValue() == "wr_idle" ? mp.wrIdle : mp.rdIdle;
    if (drain)
      ready = ready ? (Value)comb::AndOp::create(hb, loc, ready, drain, false)
                    : drain;
  }
  Value done = mp.done;
  if (storeOp) {
    if (mp.wrDone) {
      // rw faces split write completion out (AXI dyn rw ports).
      done = mp.wrDone;
    } else if (mp.rdData) {
      // Readable port without a split write-done (on-chip rw arbiter
      // faces): `done` covers READS only — a store completion-stall would
      // deadlock. Keep the fixed-latency budget for stores (bounded
      // on-chip latency), with only the ready/one-shot issue machinery.
      done = Value();
    }
    // Write-only ports: `done` IS the store completion — stall on it.
  }
  std::string base =
      seqDyn->namePrefix + "_seqdyn" + std::to_string((*seqDyn->counter)++);

  // Latch hold gate: latches persist while the frame stays active and the
  // loop is not advancing to its next iteration (the COND-bypass FSM keeps
  // frameActive high across back-to-back iterations, so the advance edge
  // is the only reset between them).
  Value latchHold = seqDyn->frameActive;
  if (seqDyn->advanceEdge) {
    Value notAdvance = comb::createOrFoldNot(hb, loc, seqDyn->advanceEdge);
    latchHold = comb::AndOp::create(hb, loc, latchHold, notAdvance, false);
  }

  // Accepted-latch: one-shot issue. Set on the issue handshake, cleared
  // when the frame deactivates (between frames) or the iteration advances.
  // Registered, so an enable pulse under a same-cycle stall from another
  // access still marks this access issued.
  Backedge accNextBE = seqDyn->bb->get(i1);
  auto accReg =
      seq::CompRegOp::create(hb, loc, Value(accNextBE), seqDyn->clk,
                             seqDyn->rst, zero, hb.getStringAttr(base + "_acc"));
  Value notAcc = comb::createOrFoldNot(hb, loc, accReg);
  Value issueHandshake = comb::AndOp::create(
      hb, loc, gate,
      ready ? (Value)comb::AndOp::create(hb, loc, ready, notAcc, false)
            : notAcc,
      false);
  Value accNext = comb::AndOp::create(
      hb, loc, comb::OrOp::create(hb, loc, accReg, issueHandshake, false),
      latchHold, false);
  accNextBE.setValue(accNext);

  // "A request from this access is outstanding, or is being made this very
  // cycle." For an UNPREDICATED access this is a tautology by the time
  // anything below consults it (the issue gate has already fired, or the
  // ready-stall is holding the state at it), so it is only materialised for a
  // predicated one — unpredicated designs keep bit-identical RTL. For a
  // predicated one it is the whole correctness argument: an access whose
  // condition was false never handshakes, so `acc` stays low, and every wait
  // below must fold away rather than wait forever for a completion nobody
  // asked for.
  Value issued;
  if (predicate)
    issued = comb::OrOp::create(hb, loc, accReg, issueHandshake, false);

  // Ready stall: want to issue but the port can't take it.
  if (ready) {
    Value notReady = comb::createOrFoldNot(hb, loc, ready);
    Value readyStall = comb::AndOp::create(
        hb, loc, comb::AndOp::create(hb, loc, gate, notAcc, false), notReady,
        false);
    seqDyn->stallTerms->push_back({cycleGate, readyStall});
  }

  // Done-latch: sticky completion seen since this access issued. The pulse
  // is attributed with the REGISTERED accepted bit (a same-cycle issue of a
  // later access on the same port cannot steal it) AND the not-yet-seen bit
  // (the FIRST post-issue pulse belongs to this access; later pulses on the
  // shared port belong to later accesses and must not re-trigger the data
  // capture).
  Value doneMine;
  Value seenFed;
  if (done) {
    Backedge seenNextBE = seqDyn->bb->get(i1);
    auto seenReg = seq::CompRegOp::create(hb, loc, Value(seenNextBE),
                                          seqDyn->clk, seqDyn->rst, zero,
                                          hb.getStringAttr(base + "_seen"));
    Value notSeenReg = comb::createOrFoldNot(hb, loc, seenReg);
    doneMine = comb::AndOp::create(
        hb, loc, comb::AndOp::create(hb, loc, done, accReg, false),
        notSeenReg, false);
    // Multi-outstanding read attribution: this port's `done` pulse belongs to
    // the OLDEST un-seen read (single-ID master ⇒ responses in issue order).
    // Gate this load's capture on the previous read's REGISTERED `seen` so it
    // only fires on the NEXT pulse, not the one the previous read already
    // consumed. Then record this read's `seen` as the chain tail. Loads only —
    // stores don't capture data and the tested sequential kernels keep one
    // store per port in flight.
    if (loadOp && seqDyn->prevReadSeen) {
      Value prev = seqDyn->prevReadSeen->lookup(memVal);
      if (prev)
        doneMine = comb::AndOp::create(hb, loc, doneMine, prev, false);
      // The chain tail is "no read up to this one is pending". Issued, this
      // read is seen only after the reads before it (its capture waits on
      // them), so its `seen` says so. A predicated read that never issued
      // passes the chain on as it found it: recording a bare `seen` (which
      // can never set) would wedge every later read on the port, and
      // recording "done" would let the next read take an earlier read's
      // pulse (nussinov's table reads at cycles 98 to 101 under alternating
      // conditions: the read at 100 took the one at 98's response past the
      // one at 99, which had not issued).
      // Whether it issued, by its registered `acc`: a later read waits for
      // its pulse only after it issued itself, a cycle past this one's
      // chance (one port, one issue a cycle, in order), so this one's `acc`
      // is set by then or never will be. The same-cycle handshake would put
      // the FSM's decode and the port's ready on every read's capture, a
      // ripple through the port's reads into the frame's stall (nussinov:
      // 13 LUT levels into an iter arg's enable, -1.05 ns at 3.33).
      Value tail = seenReg;
      if (issued) {
        Value skipped = comb::createOrFoldNot(hb, loc, accReg);
        if (prev)
          skipped = comb::AndOp::create(hb, loc, skipped, prev, false);
        tail = comb::OrOp::create(hb, loc, tail, skipped, false);
      }
      (*seqDyn->prevReadSeen)[memVal] = tail;
    }
    Value seenNext = comb::AndOp::create(
        hb, loc, comb::OrOp::create(hb, loc, seenReg, doneMine, false),
        latchHold, false);
    seenNextBE.setValue(seenNext);
    // Live bypass: a pulse arriving exactly at the check state stalls
    // nothing.
    seenFed = comb::OrOp::create(hb, loc, seenReg, doneMine, false);

    // Completion stall: hold the last budget state until the pulse landed —
    // but only if this access issued. A predicated store whose condition was
    // false has no write in flight and no `wr_done` coming, and stalling on
    // it hangs the loop forever (find_first's `out[0] = i` on any iteration
    // that does not match).
    // Past a 1-cycle budget the last budget cycle comes after the issue, so
    // the registered `acc` says whether it issued (the same-cycle handshake
    // would put the FSM's decode on the stall).
    Value notSeen = comb::createOrFoldNot(hb, loc, seenFed);
    Value doneStall = comb::AndOp::create(hb, loc, lastGate, notSeen, false);
    if (issued)
      doneStall = comb::AndOp::create(hb, loc, doneStall,
                                      lastC > atOffset ? Value(accReg) : issued,
                                      false);
    seqDyn->stallTerms->push_back({lastGate, doneStall});
  }

  // Drive the port with MERGE semantics: several serialized accesses share
  // one port's drive slot per frame (the static helpers overwrite it — the
  // pre-existing sequential clobbering bug: only the last-lowered access
  // ever reached the port). Enables are disjoint by construction (distinct
  // frame-cycle gates, one-shot accepted latches), so each access muxes its
  // address/data in under its own enable and ORs its enable in.
  unsigned port = getBindingPort(op);
  PortDrivesRef pref = portRef(mp, port);
  SmallVector<unsigned> widths = loadOp ? loadOp.getAddrWidths()
                                        : storeOp.getAddrWidths();
  auto indices = loadOp ? loadOp.getIndices() : storeOp.getIndices();
  if (indices.size() != widths.size())
    return op->emitError("memory access index count (")
           << indices.size() << ") does not match memory rank ("
           << widths.size() << ")";
  pref.addrs->resize(widths.size());
  for (auto [d, idx] : llvm::enumerate(indices)) {
    Value addr = mapping.lookup(idx);
    addr = resizeIntTo(builder, loc, addr, widths[d]);
    Value &slot = (*pref.addrs)[d];
    slot = slot ? (Value)comb::MuxOp::create(builder, loc, issueHandshake,
                                             addr, slot)
                : addr;
  }

  if (loadOp) {
    if (loadOp.requiresReadEnable()) {
      Value &en = *pref.rdEn;
      en = en ? (Value)comb::OrOp::create(builder, loc, en, issueHandshake,
                                          false)
              : issueHandshake;
    }
    // FWFT stream pop (declared-zero read latency + read-enable): the beat
    // is valid ON the pop cycle and the FIFO head advances right after, so
    // the doneMine-timed capture below would latch the NEXT beat (accReg
    // registers one cycle behind the pop). Capture at issue instead —
    // issueHandshake is gated on the port's beat-valid `ready`, so the
    // captured datum is exactly the popped beat. Acceptance is completion:
    // the ready-stall above already holds the state until the beat lands.
    // A consumer the schedule chained into the pop's own cycle (it has
    // latency 0: an `a * x` beside its pop) reads the beat itself; the
    // register holds the previous one until the cycle ends. A consumer in a
    // later cycle reads the register (`fwftCaps`): through the select it
    // would sit behind the handshake's cone (state, ready, the one-shot
    // latch) in a cycle the schedule gave it whole — gemm's `alpha *
    // A[i][k]`, a cycle after its pop, missed timing by that.
    if (loadOp.requiresReadEnable() && loadOp.getReadLatency() == 0 &&
        pref.rdData && *pref.rdData) {
      auto capReg = seq::CompRegClockEnabledOp::create(
          hb, loc, *pref.rdData, seqDyn->clk, issueHandshake, seqDyn->rst,
          hw::ConstantOp::create(hb, loc, (*pref.rdData).getType(), 0),
          hb.getStringAttr(base + "_cap"));
      mapping.map(
          loadOp.getResult(),
          comb::MuxOp::create(hb, loc, issueHandshake, *pref.rdData, capReg));
      if (seqDyn->fwftCaps)
        (*seqDyn->fwftCaps)[loadOp.getResult()] = capReg;
      return success();
    }
    // Map the result to a capture register: data is valid ON the completion
    // pulse and consumers execute at later (post-stall) states.
    if (done && pref.rdData && *pref.rdData) {
      Value capCE = doneMine;
      auto capReg = seq::CompRegClockEnabledOp::create(
          hb, loc, *pref.rdData, seqDyn->clk, capCE, seqDyn->rst,
          hw::ConstantOp::create(hb, loc, (*pref.rdData).getType(), 0),
          hb.getStringAttr(base + "_cap"));
      mapping.map(loadOp.getResult(), capReg);
    } else {
      mapping.map(loadOp.getResult(), *pref.rdData);
    }
    return success();
  }

  // Data-less dynamic stores (amc.burst_copy: the data plane lives inside
  // the copy engine) drive only the enable.
  if (Value toStore = storeOp.getValueToStore()) {
    Value wrData = mapping.lookup(toStore);
    Value &dataSlot = *pref.wrData;
    dataSlot = dataSlot ? (Value)comb::MuxOp::create(builder, loc,
                                                     issueHandshake, wrData,
                                                     dataSlot)
                        : wrData;
  }
  Value &wrEnSlot = *pref.wrEn;
  wrEnSlot = wrEnSlot ? (Value)comb::OrOp::create(builder, loc, wrEnSlot,
                                                  issueHandshake, false)
                      : issueHandshake;
  return success();
}

/// True if `op` is a variable-latency (dynamic) memory access that needs
/// the sequential handshake path.
static bool isSeqDynAccess(Operation *op) {
  if (auto li = dyn_cast<loopschedule::LoadInterface>(op))
    return li.isDynamic();
  if (auto si = dyn_cast<loopschedule::StoreInterface>(op))
    return si.isDynamic();
  return false;
}

//===----------------------------------------------------------------------===//
// Operator-library dispatch helpers
//===----------------------------------------------------------------------===//

/// Ops that bypass the operator-library requirement: constants,
/// extension/truncation/index_cast, plus any arith op operating purely on
/// MLIR `index` type. Loop-control increments and bounds checks are
/// `index`-typed and represent loop bookkeeping rather than the kernel
/// computation; they're left to subsequent legalization (e.g. arith
/// expansion / map-arith-to-comb) instead of being routed through the
/// operator library.
static bool isFreeArithOp(Operation *op) {
  if (isa<arith::ConstantOp, arith::IndexCastOp, arith::ExtSIOp,
          arith::ExtUIOp, arith::TruncIOp, arith::BitcastOp>(op))
    return true;
  // Arith ops whose result and all operands are `index` are loop-control
  // ops — treat as free.
  if (op->getDialect() &&
      op->getDialect()->getNamespace() == "arith") {
    auto isIndex = [](Type t) { return isa<IndexType>(t); };
    bool allIndex = llvm::all_of(op->getResultTypes(), isIndex) &&
                    llvm::all_of(op->getOperandTypes(), isIndex);
    // cmpi has an i1 result; allow it if the operand types are index.
    if (auto cmp = dyn_cast<arith::CmpIOp>(op))
      allIndex = isIndex(cmp.getLhs().getType()) &&
                 isIndex(cmp.getRhs().getType());
    if (allIndex)
      return true;
  }
  return false;
}

/// Clone the combinational body of `origOp`'s hw_match. The body's block
/// args correspond positionally to the target function's inputs, i.e.
/// `origOp->getOperand(i)`; every op but the `oplib.hw_return` is cloned in
/// order (a single `comb.<op>` for the JSON-described operators, a small
/// cone for hand-built ones such as `math.absi`), and `origOp`'s results
/// are what the `hw_return` names.
static LogicalResult
emitCombOpFromOperator(Operation *origOp, OpBuilder &builder,
                       IRMapping &mapping, oplib::HwMatchOp hwMatch) {
  Block *body = hwMatch.getBodyBlock();
  auto retOp = dyn_cast_or_null<oplib::HwReturnOp>(body->getTerminator());
  if (!retOp || body->getOperations().size() < 2)
    return origOp->emitOpError(
        "comb-op hw_match body is missing its template op");
  if (retOp.getNumOperands() != origOp->getNumResults())
    return origOp->emitOpError("comb-op hw_match returns ")
           << retOp.getNumOperands() << " values for an op with "
           << origOp->getNumResults() << " results";

  // Map body block args -> origOp operands.
  IRMapping bodyMap;
  for (auto [arg, operand] :
       llvm::zip(body->getArguments(), origOp->getOperands())) {
    bodyMap.map(arg, mapping.lookup(operand));
  }
  // A constant the body used may have been hoisted out of it (canonicalize
  // moves constants to the enclosing `oplib.operator`, which is isolated):
  // clone such operands on demand so nothing in the kernel module refers
  // into the library.
  auto resolveOperand = [&](Value v) -> LogicalResult {
    if (bodyMap.contains(v))
      return success();
    Operation *def = v.getDefiningOp();
    if (!def || !def->hasTrait<OpTrait::ConstantLike>())
      return origOp->emitOpError("comb-op hw_match body uses ")
             << v << " from outside its block";
    builder.clone(*def, bodyMap);
    return success();
  };
  for (auto &op : *body) {
    if (isa<oplib::HwReturnOp>(op))
      continue;
    for (Value v : op.getOperands())
      if (failed(resolveOperand(v)))
        return failure();
    builder.clone(op, bodyMap);
  }
  for (auto [oldRes, retVal] :
       llvm::zip(origOp->getResults(), retOp.getOperands())) {
    if (failed(resolveOperand(retVal)))
      return failure();
    mapping.map(oldRes, bodyMap.lookup(retVal));
  }
  return success();
}

/// The constant an extern port is driven with for `origOp`, at the port's
/// width. An `oplib.attr = "<name>"` port: the integer value of `origOp`'s
/// attribute `<name>` (an integer or integer-backed enum attribute, e.g. a
/// cmpf predicate). An `oplib.opcode = {<op name> = <n>, ...}` port: the
/// opcode of `origOp`'s operation, e.g. a core's add or subtract.
static FailureOr<Value> attrPortConstant(Operation *origOp, OpBuilder &builder,
                                         Attribute drive, Type portType,
                                         StringRef opName) {
  IntegerAttr value;
  if (auto attrName = dyn_cast<StringAttr>(drive)) {
    value = dyn_cast_or_null<IntegerAttr>(origOp->getAttr(attrName));
    if (!value)
      return origOp->emitOpError("operator '")
             << opName << "' drives a port from attribute '"
             << attrName.getValue()
             << "', which the op does not carry as an integer";
  } else {
    auto opcodes = cast<DictionaryAttr>(drive);
    value = opcodes.getAs<IntegerAttr>(origOp->getName().getStringRef());
    if (!value)
      return origOp->emitOpError("operator '")
             << opName << "' has no opcode for this operation";
  }
  return Value(hw::ConstantOp::create(
      builder, origOp->getLoc(),
      APInt(portType.getIntOrFloatBitWidth(), value.getInt())));
}

/// Materialize an `hw.instance` of the operator's extern for `origOp` by
/// cloning the `oplib.hw_instance` op inside `templateInst` and
/// substituting its operands. Clock / reset are wired from the enclosing
/// `hw.module`'s `clk` / `rst`. The clock-enable port (if present) is
/// tied to a constant `1 : i1`. Per-operand / per-result routing uses
/// the extern's `oplib.clock` / `oplib.reset` / `oplib.enable` /
/// `oplib.operand = N` / `oplib.result = N` per-port attrs stamped by
/// `OperatorLibraryLoader::makePortAttrDict`. A port tagged
/// `oplib.attr = "<name>"` is a constant from the op's attribute `<name>`
/// (attrPortConstant), e.g. the predicate a compare core's wrapper decodes;
/// one tagged `oplib.opcode` the opcode of the op's operation, e.g. an add
/// or a subtract on one core.
/// A port tagged `oplib.valid` is the op's gate (`shareGate`, high in the
/// cycles it issues, stalls excluded): an operator with state takes one
/// step per execution of its op, e.g. an accumulator one beat.
///
/// A shared instance's operands are muxed in under `selectGate` where the
/// caller has one, else `shareGate`: high in the cycles the op issues, but
/// stalled ones included. In a stalled cycle nothing takes the operator's
/// result (its CE and the registers past it hold), so the select can leave
/// the stall out, and with it the pipeline's whole handshake cone (fdtd_2d
/// over AXI ran its ready/done logic into a shared multiplier's operands).
static LogicalResult
emitHwInstanceFromOperator(
    Operation *origOp, OpBuilder &builder, IRMapping &mapping,
    ModuleOp moduleOp, oplib::HwInstanceOp templateInst, Value clk, Value rst,
    llvm::StringMap<unsigned> &uniquer, StringRef opName, Value opCE = {},
    Value shareGate = {},
    llvm::DenseMap<std::pair<mlir::StringAttr, int64_t>,
                   SharedOperatorInstance> *sharedOps = nullptr,
    Value selectGate = {}, unsigned latency = 0, bool outlivesFrame = false) {
  auto externOp = moduleOp.lookupSymbol<hw::HWModuleExternOp>(
      templateInst.getModuleNameAttr().getValue());
  if (!externOp)
    return origOp->emitOpError("operator '")
           << opName << "' references unknown extern module @"
           << templateInst.getModuleName();

  auto inputAttrs = externOp.getAllInputAttrs();
  auto outputAttrs = externOp.getAllOutputAttrs();

  // Map each op-result to the instance output carrying `oplib.result = N`.
  auto mapResults = [&](hw::InstanceOp instOp) {
    unsigned outIdx = 0;
    for (auto port : externOp.getPortList()) {
      if (port.dir != hw::ModulePort::Direction::Output)
        continue;
      DictionaryAttr portAttrs =
          outIdx < outputAttrs.size()
              ? dyn_cast_or_null<DictionaryAttr>(outputAttrs[outIdx])
              : DictionaryAttr();
      if (portAttrs) {
        if (auto resIdxAttr =
                dyn_cast_or_null<IntegerAttr>(portAttrs.get("oplib.result"))) {
          unsigned j = resIdxAttr.getInt();
          if (j < origOp->getNumResults())
            mapping.map(origOp->getResult(j), instOp.getResult(outIdx));
        }
      }
      ++outIdx;
    }
  };

  // Shared-instance path: the binding pass proved same-(operator, binding)
  // ops never issue in the same cycle, so a later user joins the first
  // user's instance — operands muxed in under this user's activation gate,
  // CE narrowed to the AND of the users' CEs (see SharedOperatorInstance).
  // The users' selects are therefore one-hot (at most one is high), and
  // each operand is their AND-OR, `|(select_i & operand_i)`: a balanced
  // tree, two LUT levels up to 18 users, where a chain of 2:1 muxes would
  // keep a priority among them that is never needed, a level per two
  // users. The first user's operands stay on the instance while no other
  // user's select is high, `operand_0 & ~|(select_i, i > 0)`, as they did
  // at the bottom of that chain: a value computed from the instance's
  // result and read in a later cycle than the op's (an iter-arg update a
  // frame samples at its end, which nothing captures) reads it from the
  // first user's operands (nussinov's max; in f64 over the 1-cycle add's
  // result). The operator need not be
  // pipelined, its operands registered: a combinational one takes the mux
  // on the path the schedule chained it on, which operator binding sizes
  // the sharing to (its slack). A simulation assertion checks the selects
  // are one-hot.
  auto bindingAttr =
      origOp->getAttrOfType<IntegerAttr>("loopschedule.binding");
  // Debug escape hatch: LOOPSCHEDULE_NO_SHARED_OPERATORS=1 gives every
  // user its own instance (isolates shared-join bugs from schedule bugs).
  bool shareable = bindingAttr && shareGate && sharedOps &&
                   !::getenv("LOOPSCHEDULE_NO_SHARED_OPERATORS");
  std::pair<mlir::StringAttr, int64_t> shareKey;
  if (shareable) {
    shareKey = {builder.getStringAttr(opName), bindingAttr.getInt()};
    auto it = sharedOps->find(shareKey);
    if (it != sharedOps->end()) {
      SharedOperatorInstance &shared = it->second;
      Value select = selectGate ? selectGate : shareGate;
      Location loc = origOp->getLoc();
      auto term = [&](Value sel, Value v) -> Value {
        int64_t width = hw::getBitWidth(v.getType());
        Value mask = width == 1 ? sel
                                : (Value)comb::ReplicateOp::create(
                                      builder, loc, sel, (int32_t)width);
        return comb::AndOp::create(builder, loc, mask, v, false);
      };
      shared.operandOr.resize(shared.operandPortForIdx.size(), nullptr);
      SmallVector<Value> laterSelects{select};
      if (shared.laterSelect)
        laterSelects.append(shared.laterSelect->operand_begin(),
                            shared.laterSelect->operand_end());
      Operation *laterSelect =
          comb::OrOp::create(builder, loc, laterSelects, false);
      Value noLater =
          comb::createOrFoldNot(builder, loc, laterSelect->getResult(0));
      for (auto [j, idx] : llvm::enumerate(shared.operandPortForIdx)) {
        if (idx < 0)
          continue;
        if (j >= origOp->getNumOperands())
          return origOp->emitOpError("operator '")
                 << opName << "' shared instance expects operand " << j;
        Value mine = mapping.lookup(origOp->getOperand(j));
        Value cur = shared.instOp->getOperand(idx);
        if (!isa<IntegerType>(mine.getType()) ||
            mine.getType() != cur.getType()) {
          shared.instOp->setOperand(
              idx, comb::MuxOp::create(builder, loc, select, mine, cur));
          continue;
        }
        Operation *oldOr = shared.operandOr[j];
        // The first user's operand, read back from its term's AND.
        Value first =
            oldOr ? oldOr->getOperand(0).getDefiningOp()->getOperand(1) : cur;
        SmallVector<Value> terms{term(noLater, first)};
        if (oldOr)
          terms.append(std::next(oldOr->operand_begin()),
                       oldOr->operand_end());
        terms.push_back(term(select, mine));
        auto newOr = comb::OrOp::create(builder, loc, terms, false);
        shared.instOp->setOperand(idx, newOr);
        shared.operandOr[j] = newOr;
        if (oldOr && oldOr->use_empty()) {
          Operation *oldFirst = oldOr->getOperand(0).getDefiningOp();
          oldOr->erase();
          if (oldFirst && oldFirst->use_empty())
            oldFirst->erase();
        }
      }
      if (shared.laterSelect && shared.laterSelect->use_empty())
        shared.laterSelect->erase();
      shared.laterSelect = laterSelect;
      // Check in simulation that no two users issue in one cycle (off in
      // reset), which the AND-OR, like any mux of them, relies on.
      {
        Value both = comb::AndOp::create(
            builder, loc, select, shared.anySelect->getResult(0), false);
        Value hwClk = isa<seq::ClockType>(shared.clk.getType())
                          ? (Value)seq::FromClockOp::create(builder, loc,
                                                            shared.clk)
                          : shared.clk;
        verif::ClockedAssertOp::create(
            builder, loc, comb::createOrFoldNot(builder, loc, both),
            verif::ClockEdge::Pos, hwClk,
            comb::createOrFoldNot(builder, loc, shared.rst),
            builder.getStringAttr("shared_operator_one_user"));
        SmallVector<Value> anySelects(shared.anySelect->operand_begin(),
                                      shared.anySelect->operand_end());
        anySelects.push_back(select);
        shared.anySelect =
            comb::OrOp::create(builder, loc, anySelects, false);
      }
      for (auto [drive, idx] : shared.attrPorts) {
        Value cur = shared.instOp->getOperand(idx);
        auto mine =
            attrPortConstant(origOp, builder, drive, cur.getType(), opName);
        if (failed(mine))
          return failure();
        if (*mine == cur)
          continue;
        shared.instOp->setOperand(idx,
                                  comb::MuxOp::create(builder, origOp->getLoc(),
                                                      select, *mine, cur));
      }
      if (shared.ceInputIdx >= 0) {
        Value oneI1Local = hw::ConstantOp::create(
            builder, origOp->getLoc(), builder.getI1Type(), (int64_t)1);
        Value myCE = opCE ? opCE : oneI1Local;
        // The users' CEs, the first user's being the instance's CE until a
        // second joins.
        SmallVector<Value> ces;
        if (shared.userCEs)
          ces.append(shared.userCEs->operand_begin(),
                     shared.userCEs->operand_end());
        else
          ces.push_back(shared.ce);
        ces.push_back(myCE);
        if (shared.userCEs)
          shared.userCEs->erase();
        shared.userCEs = comb::AndOp::create(builder, loc, ces, false);
        auto isTrue = [](Value v) {
          auto c = v.getDefiningOp<hw::ConstantOp>();
          return c && c.getValue().isAllOnes();
        };
        shared.outlivesFrame |= outlivesFrame;
        Value newCE;
        if (shared.latency == 0 || !shared.outlivesFrame ||
            llvm::all_of(ces, [&](Value c) {
              return c == ces.front() || (isTrue(c) && isTrue(ces.front()));
            })) {
          // One stall domain, a combinational instance, or users whose
          // results all land in their contexts (a pipeline's, a frame's
          // that ends after them), which run one at a time: their CEs.
          newCE = myCE == shared.ce ? shared.ce
                                    : (Value)comb::AndOp::create(
                                          builder, loc, shared.ce, myCE);
        } else {
          // Across stall domains, with a result in flight past its frame
          // (while later frames, or the children the frame launched, run),
          // a user's stall freezes the instance only while it has an
          // operation in it, from its issue through the cycle its result
          // is ready (read there, or captured). A context that does not
          // stall, or has nothing in flight, would otherwise be frozen by
          // another's: correlation's
          // `sqrt(float_n)`, in flight from a one-cycle function frame,
          // froze while the loop the frame launched waited on a load, and
          // the frame's capture, counting plain cycles, took the output
          // before the result.
          if (!shared.ceTap)
            shared.ceTap =
                comb::AndOp::create(builder, loc, ValueRange{oneI1Local},
                                    false);
          Value tap = shared.ceTap->getResult(0);
          Value clock = isa<seq::ClockType>(shared.clk.getType())
                            ? shared.clk
                            : (Value)seq::ToClockOp::create(builder, loc,
                                                            shared.clk);
          Value hwClk = isa<seq::ClockType>(shared.clk.getType())
                            ? (Value)seq::FromClockOp::create(builder, loc,
                                                              shared.clk)
                            : shared.clk;
          Value falseI1 =
              hw::ConstantOp::create(builder, loc, builder.getI1Type(), 0);
          SmallVector<Value> selects(shared.anySelect->operand_begin(),
                                     shared.anySelect->operand_end());
          shared.inFlight.resize(ces.size());
          SmallVector<Value> terms;
          for (auto [i, ce] : llvm::enumerate(ces)) {
            if (!shared.inFlight[i]) {
              SmallVector<Value> bits{selects[i]};
              for (unsigned k = 1; k <= shared.latency; ++k)
                bits.push_back(seq::CompRegClockEnabledOp::create(
                    builder, loc, bits.back(), clock, tap, shared.rst,
                    falseI1,
                    builder.getStringAttr(
                        (shared.instOp.getInstanceName() + "_user" +
                         Twine(i) + "_in_flight_d" + Twine(k))
                            .str())));
              shared.inFlight[i] =
                  comb::OrOp::create(builder, loc, bits, false);
              // Two users in flight at once whose contexts stall apart
              // would need the instance to run for one and freeze for the
              // other: check in simulation that it never happens.
              Value frozen = comb::AndOp::create(
                  builder, loc,
                  ValueRange{shared.inFlight[i], ce,
                             comb::createOrFoldNot(builder, loc, tap)},
                  false);
              verif::ClockedAssertOp::create(
                  builder, loc, comb::createOrFoldNot(builder, loc, frozen),
                  verif::ClockEdge::Pos, hwClk,
                  comb::createOrFoldNot(builder, loc, shared.rst),
                  builder.getStringAttr("shared_operator_stall_domain"));
            }
            if (!isTrue(ce))
              terms.push_back(comb::OrOp::create(
                  builder, loc,
                  comb::createOrFoldNot(builder, loc, shared.inFlight[i]),
                  ce, false));
          }
          newCE = terms.empty() ? oneI1Local
                  : terms.size() == 1
                      ? terms.front()
                      : (Value)comb::AndOp::create(builder, loc, terms,
                                                   false);
          shared.ceTap->setOperand(0, newCE);
        }
        shared.instOp->setOperand(shared.ceInputIdx, newCE);
        shared.ce = newCE;
      }
      mapResults(shared.instOp);
      return success();
    }
  }

  Value oneI1 = hw::ConstantOp::create(builder, origOp->getLoc(),
                                       builder.getI1Type(), (int64_t)1);
  Value clkValue = clk;

  SmallVector<Value> instanceOperands;
  SharedOperatorInstance sharedEntry;
  unsigned inIdx = 0;
  for (auto port : externOp.getPortList()) {
    if (port.dir != hw::ModulePort::Direction::Input)
      continue;
    DictionaryAttr portAttrs =
        inIdx < inputAttrs.size()
            ? dyn_cast_or_null<DictionaryAttr>(inputAttrs[inIdx])
            : DictionaryAttr();
    Value driver;
    if (portAttrs && portAttrs.get("oplib.clock")) {
      if (clkValue.getType() != port.type &&
          isa<seq::ClockType>(clkValue.getType()))
        clkValue = seq::FromClockOp::create(builder, origOp->getLoc(), clk);
      driver = clkValue;
    } else if (portAttrs && portAttrs.get("oplib.reset")) {
      driver = rst;
    } else if (portAttrs && portAttrs.get("oplib.valid")) {
      if (!shareGate)
        return origOp->emitOpError("operator '")
               << opName << "' needs the cycles its op issues (a valid "
               << "port), which are not known here";
      driver = shareGate;
    } else if (portAttrs && portAttrs.get("oplib.enable")) {
      // Pipelined operators (e.g. int_mul_pipe_*) shift internally every
      // enabled cycle. In a context that can stall (a pipeline waiting on
      // dyn-latency expects, a sequential frame stalled on a handshake),
      // the operator must freeze with the stage/frame registers — a free-
      // running CE lets in-flight values march out of the operator pipe
      // during the stall and be lost or double-consumed.
      driver = opCE ? opCE : oneI1;
      sharedEntry.ceInputIdx = (int)instanceOperands.size();
      sharedEntry.ce = driver;
      sharedEntry.latency = latency;
      sharedEntry.outlivesFrame = outlivesFrame;
    } else if (portAttrs) {
      if (auto opIdxAttr =
              dyn_cast_or_null<IntegerAttr>(portAttrs.get("oplib.operand"))) {
        unsigned j = opIdxAttr.getInt();
        if (j >= origOp->getNumOperands())
          return origOp->emitOpError("operator '")
                 << opName << "' extern port operand index " << j
                 << " exceeds op operand count";
        driver = mapping.lookup(origOp->getOperand(j));
        if (sharedEntry.operandPortForIdx.size() <= j)
          sharedEntry.operandPortForIdx.resize(j + 1, -1);
        sharedEntry.operandPortForIdx[j] = (int)instanceOperands.size();
      } else if (Attribute drive =
                     isa_and_nonnull<StringAttr>(portAttrs.get("oplib.attr"))
                         ? portAttrs.get("oplib.attr")
                         : dyn_cast_or_null<DictionaryAttr>(
                               portAttrs.get("oplib.opcode"))) {
        auto constant =
            attrPortConstant(origOp, builder, drive, port.type, opName);
        if (failed(constant))
          return failure();
        driver = *constant;
        sharedEntry.attrPorts.emplace_back(drive,
                                           (int)instanceOperands.size());
      }
    }
    if (!driver)
      return origOp->emitOpError("operator '")
             << opName << "' extern input port #" << inIdx
             << " is missing an oplib role attr";
    instanceOperands.push_back(driver);
    ++inIdx;
  }

  // Uniquify the instance name across the enclosing hw.module.
  unsigned tag = uniquer[opName]++;
  std::string instanceName =
      (templateInst.getInstanceName() + "_" + std::to_string(tag)).str();

  auto instOp = hw::InstanceOp::create(
      builder, origOp->getLoc(), externOp,
      builder.getStringAttr(instanceName), instanceOperands);

  if (shareable) {
    sharedEntry.instOp = instOp;
    sharedEntry.anySelect = comb::OrOp::create(
        builder, origOp->getLoc(),
        ValueRange{selectGate ? selectGate : shareGate}, false);
    sharedEntry.clk = clk;
    sharedEntry.rst = rst;
    (*sharedOps)[shareKey] = sharedEntry;
  }

  mapResults(instOp);
  return success();
}

/// Dispatch a single compute op to either a comb-op materialization or an
/// hw.instance materialization based on the operator's hw_match.
static LogicalResult
emitOpFromOperatorLibrary(Operation *origOp, OpBuilder &builder,
                          IRMapping &mapping, ModuleOp moduleOp, Value clk,
                          Value rst, llvm::StringMap<unsigned> &uniquer,
                          analysis::OperatorLibraryAnalysis &ola,
                          Value opCE = {}, Value shareGate = {},
                          llvm::DenseMap<std::pair<mlir::StringAttr, int64_t>,
                                         SharedOperatorInstance> *sharedOps =
                              nullptr,
                          Value selectGate = {}, bool outlivesFrame = false) {
  auto operatorAttr =
      origOp->getAttrOfType<SymbolRefAttr>("loopschedule.operator");
  if (!operatorAttr)
    return origOp->emitOpError(
        "LoopScheduleToFSM: missing loopschedule.operator attribute; "
        "operator-allocation must run before this pass");

  StringRef opName = ola.getOperatorBySymbol(operatorAttr);
  oplib::HwMatchOp hwMatch = ola.getHwMatchOp(opName);
  if (!hwMatch)
    return origOp->emitOpError("operator '")
           << opName << "' has no hw_match in the operator library";

  // Dispatch by inspecting the hw_match body: an `oplib.hw_instance`
  // names the referenced extern; anything else (comb op, etc.) is
  // cloned as-is via `emitCombOpFromOperator`.
  for (auto &op : *hwMatch.getBodyBlock()) {
    if (auto inst = dyn_cast<oplib::HwInstanceOp>(op))
      return emitHwInstanceFromOperator(
          origOp, builder, mapping, moduleOp, inst, clk, rst, uniquer, opName,
          opCE, shareGate, sharedOps, selectGate,
          ola.getOperatorLatency(opName), outlivesFrame);
  }
  return emitCombOpFromOperator(origOp, builder, mapping, hwMatch);
}

//===----------------------------------------------------------------------===//
// Frame body lowering
//===----------------------------------------------------------------------===//

/// Lower ops inside an `at` body at the given `baseCycle` (the at's offset
/// within the enclosing frame). Stores are gated on `cycleGates[baseCycle]`;
/// loads drive their addresses combinationally.
LogicalResult LoopScheduleToFSMPass::lowerAtBody(
    Block *body, OpBuilder &builder, IRMapping &mapping,
    ArrayRef<Value> cycleGates, unsigned baseCycle,
    DenseMap<Value, MemPortMapping> &memPorts, ModuleOp moduleOp, Value clk,
    Value rst, SeqDynCtx *seqDyn, SeqPortMuxCtx *seqMux, Value opCE) {
  if (seqMux)
    seqMux->cycle = baseCycle;
  auto pickGate = [&](unsigned c) -> Value {
    assert(c < cycleGates.size() &&
           "issue cycle exceeds enclosing frame latency");
    return cycleGates[c];
  };
  // Recursive body-processor: handles ops including nested
  // `loopschedule.if` by AND'ing the condition into the store/load
  // gates for body ops. See the pipeline-stage counterpart in
  // lowerPipelineChild for the same pattern.
  //
  // `pred` is the conjunction of the enclosing `loopschedule.if` conditions
  // (null at the top level). It is carried ALONGSIDE the gate rather than
  // recovered from it: a dynamic access needs to know not just when to issue
  // but whether it is issuing at all this iteration, because everything that
  // waits on its completion must fold away when it is not.
  std::function<LogicalResult(Operation *, Value, Value)> processOp =
      [&](Operation *inner, Value gate, Value pred) -> LogicalResult {
    if (isa<LoopScheduleYieldOp, LoopScheduleIterArgUpdateOp>(inner))
      return success();
    if (isa<LoopScheduleSequentialOp, LoopSchedulePipelineOp,
            LoopScheduleLaunchOp>(inner))
      return success();
    if (auto ifOp = dyn_cast<LoopScheduleIfOp>(inner)) {
      Value cond = mapping.lookup(ifOp.getCond());
      Value innerGate = comb::AndOp::create(builder, inner->getLoc(),
                                              gate, cond);
      Value innerPred =
          pred ? (Value)comb::AndOp::create(builder, inner->getLoc(), pred,
                                            cond)
               : cond;
      for (auto &nested : ifOp.getBody().front()) {
        if (auto yieldOp = dyn_cast<LoopScheduleYieldOp>(&nested)) {
          for (auto [res, val] :
               llvm::zip(ifOp.getResults(), yieldOp.getOperands()))
            mapping.map(res, mapping.lookup(val));
          continue;
        }
        if (failed(processOp(&nested, innerGate, innerPred)))
          return failure();
      }
      return success();
    }
    if (isSeqDynAccess(inner))
      return lowerSeqDynAccess(inner, builder, mapping, memPorts, gate,
                               pickGate(baseCycle), baseCycle, seqDyn, pred);
    if (auto storeOp = dyn_cast<HWStoreLoweringInterface>(inner))
      return handleHWStore(storeOp, builder, mapping, gate, memPorts, seqMux);
    if (auto loadOp = dyn_cast<HWLoadLoweringInterface>(inner)) {
      if (failed(handleHWLoad(loadOp, builder, mapping, memPorts, gate, seqMux)))
        return failure();
      return keepSlowRead(loadOp, builder, mapping, opCE, clk, rst,
                          "frame_read_" + Twine(frameHoldCounter++));
    }
    // An op whose result is ready in the frame freezes only while the frame
    // stalls in its cycles, issue to ready, as Vitis gates a core's enable
    // by the states it is in flight: the whole frame's stall would put every
    // dynamic access's handshake on its enable.
    unsigned latency = computeOpCycleLatency(inner, operatorLibrary);
    bool outlivesFrame = baseCycle + latency >= cycleGates.size();
    Value ce = opCE;
    if (!outlivesFrame && seqDyn && seqDyn->windowCE)
      if (Value window = seqDyn->windowCE(baseCycle, latency))
        ce = window;
    return emitComputeOp(inner, builder, mapping, moduleOp, clk, rst, ce,
                         /*shareGate=*/gate, /*selectGate=*/{}, outlivesFrame);
  };
  for (auto &op : *body) {
    if (failed(processOp(&op, pickGate(baseCycle), /*pred=*/Value())))
      return failure();
  }
  return success();
}

LogicalResult LoopScheduleToFSMPass::emitComputeOp(
    Operation *op, OpBuilder &builder, IRMapping &mapping, ModuleOp moduleOp,
    Value clk, Value rst, Value opCE, Value shareGate, Value selectGate,
    bool outlivesFrame) {
  // `arith.bitcast` is how AMC's legalize-float-types carries a float
  // through the integer-only HW layer: an fp operator's float operands and
  // results are bitcast to/from same-width integers, and on a wire those
  // are the same bits. Map it as an identity rather than cloning it, so no
  // float-typed value is ever materialized below this point.
  if (auto bc = dyn_cast<arith::BitcastOp>(op)) {
    Value in = mapping.lookupOrNull(bc.getIn());
    if (!in)
      return bc.emitOpError("bitcast operand was not lowered");
    mapping.map(bc.getResult(), in);
    return success();
  }

  // Constants and free-pass casts (extsi/extui/trunci/index_cast) are not
  // first-class operator-library entries. They get cloned through the
  // mapping so downstream consumers see them.
  if (isFreeArithOp(op)) {
    builder.clone(*op, mapping);
    return success();
  }

  // Without a library or without a `loopschedule.operator` attribute,
  // fall back to cloning so passes that synthesize fresh arith ops after
  // operator-allocation (e.g. address-calc muli emitted by
  // memref-to-loopschedule on narrow widths) still flow through. The
  // cloned op stays as arith.* in the output IR; downstream lowerings
  // (map-arith-to-comb etc.) handle the legalization.
  auto operatorAttr =
      op->getAttrOfType<SymbolRefAttr>("loopschedule.operator");
  if (!operatorLibrary || !operatorAttr) {
    builder.clone(*op, mapping);
    return success();
  }
  return emitOpFromOperatorLibrary(op, builder, mapping, moduleOp, clk, rst,
                                    instanceUniquer, *operatorLibrary, opCE,
                                    shareGate, &sharedOperators, selectGate,
                                    outlivesFrame);
}

/// The value result `idx` of `ifOp` takes: the one its body yields (null if
/// it has none).
static Value ifYielded(LoopScheduleIfOp ifOp, unsigned idx) {
  auto yield =
      dyn_cast<LoopScheduleYieldOp>(ifOp.getBody().front().getTerminator());
  return yield && idx < yield.getNumOperands() ? yield.getOperand(idx)
                                               : Value();
}

/// The op `v` comes from, looking through the `arith.bitcast`s and
/// `loopschedule.if` wrappers that add no cycles (as computeValueCycleLatency
/// does).
static Operation *valueProducer(Value v) {
  Operation *def = v.getDefiningOp();
  while (def) {
    if (auto bitcast = dyn_cast<arith::BitcastOp>(def)) {
      v = bitcast.getIn();
    } else if (auto ifOp = dyn_cast<LoopScheduleIfOp>(def)) {
      auto yieldOp =
          dyn_cast<LoopScheduleYieldOp>(ifOp.getBody().front().getTerminator());
      unsigned idx = cast<OpResult>(v).getResultNumber();
      if (!yieldOp || idx >= yieldOp.getNumOperands())
        return def;
      v = yieldOp.getOperand(idx);
    } else {
      return def;
    }
    def = v.getDefiningOp();
  }
  return def;
}

/// Whether a static read's answer may go before its frame ends: a later read of
/// the frame, at another port of the same memory, may take turns with it at one
/// port of a RAM, which gives the last answer.
static bool mayLoseAnswer(Operation *read) {
  auto memoryOf = [](Operation *op) -> Value {
    auto load = dyn_cast<HWLoadLoweringInterface>(op);
    return load && !isSeqDynAccess(op) ? load.getMemoryValue() : Value();
  };
  Value port = memoryOf(read);
  auto at = read->getParentOfType<LoopScheduleAtOp>();
  if (!port || !port.getDefiningOp() || !at)
    return false;
  for (auto later : at->getBlock()->getOps<LoopScheduleAtOp>())
    if (later.getOffset() > at.getOffset() &&
        later
            .walk([&](Operation *op) {
              Value other = memoryOf(op);
              return other && other != port &&
                             other.getDefiningOp() == port.getDefiningOp()
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted())
      return true;
  return false;
}

LogicalResult LoopScheduleToFSMPass::lowerFrameBody(
    Block *frameBody, OpBuilder &builder, IRMapping &mapping,
    ArrayRef<Value> cycleGates,
    DenseMap<Value, MemPortMapping> &memPorts, ModuleOp moduleOp,
    Value clk, Value rst, SeqDynCtx *seqDyn, SeqPortMuxCtx *seqMux,
    Value opCE) {
  // A frame holds no registers between its cycles: an op's operands stay
  // put for the whole frame, so a combinational result reads the same in
  // every later cycle. A result from an operator instance does not: a
  // pipelined unit keeps computing on whatever its inputs show, and an
  // instance shared by binding switches its operands to another user once
  // this one has issued. Such a result -- and anything computed from it in
  // the cycle it is read directly -- is captured in the cycle it is ready
  // (issue + latency for the instance's own result) and read from that
  // register by every consumer in a later cycle (so is a read's answer that
  // another read may take the place of), including the frame's own
  // results when it is ready before the frame's last cycle; a consumer in
  // the ready cycle itself reads it directly (the schedule chained it
  // there). Unread captures fold away.
  struct Held {
    Value result;
    unsigned ready;
    Value direct, captured;
  };
  SmallVector<Held> held;
  auto readFrom = [&](unsigned cycle) {
    for (auto &h : held)
      mapping.map(h.result, cycle > h.ready ? h.captured : h.direct);
  };
  auto isMemoryAccess = [](Operation *op) {
    return isa<LoopScheduleLoadOp, LoopScheduleStoreOp, LoadInterface,
               StoreInterface>(op);
  };
  // Whether `v`, yielded by `atOp` in cycle `cycle`, is computed in that
  // cycle from an operator instance's output, or from an earlier result
  // read directly in that cycle.
  auto readsUnheld = [&](Value v, LoopScheduleAtOp atOp, unsigned cycle) {
    SmallVector<Value> worklist = {v};
    DenseSet<Value> seen;
    while (!worklist.empty()) {
      Value x = worklist.pop_back_val();
      if (!seen.insert(x).second)
        continue;
      if (llvm::any_of(held, [&](const Held &h) {
            return h.result == x && h.ready == cycle;
          }))
        return true;
      Operation *def = x.getDefiningOp();
      if (!def || def->getParentOfType<LoopScheduleAtOp>() != atOp ||
          isMemoryAccess(def))
        continue;
      if (def->hasAttr("loopschedule.binding") ||
          computeOpCycleLatency(def, operatorLibrary) > 0)
        return true;
      // An `if`'s result is what its body yields.
      if (auto ifOp = dyn_cast<LoopScheduleIfOp>(def))
        if (Value yielded =
                ifYielded(ifOp, cast<OpResult>(x).getResultNumber()))
          worklist.push_back(yielded);
      worklist.append(def->operand_begin(), def->operand_end());
    }
    return false;
  };
  // A value computed by logic of its at's own is held from its cycle too:
  // the scheduler starts a later cycle's consumer of it from a register
  // (computedInAt). So is a dynamic access's predicate the scheduler put in
  // an earlier cycle, which goes into the access's stall.
  auto readyCycle = [&](Value res, Value v, LoopScheduleAtOp atOp,
                        unsigned issue) -> std::optional<unsigned> {
    unsigned ready = issue;
    Operation *def = valueProducer(v);
    if (def && !isMemoryAccess(def)) {
      ready += computeValueCycleLatency(v, operatorLibrary);
    } else if (def && atOp->isAncestor(def) && !isSeqDynAccess(def)) {
      // A read's answer, whatever the condition that it may be under comes from.
      if (!mayLoseAnswer(def))
        return std::nullopt;
      ready += slowReadLatency(def).value_or(1);
    }
    if (ready == issue && !readsUnheld(v, atOp, issue) &&
        !capturesLogic(res, operatorLibrary))
      return std::nullopt;
    if (ready >= cycleGates.size())
      return std::nullopt;
    return ready;
  };

  for (auto &op : *frameBody) {
    if (isa<LoopScheduleYieldOp>(&op))
      continue;
    if (auto atOp = dyn_cast<LoopScheduleAtOp>(&op)) {
      unsigned offset = (unsigned)atOp.getOffset();
      readFrom(offset);
      if (failed(lowerAtBody(&atOp.getBodyBlock(), builder, mapping, cycleGates,
                             offset, memPorts, moduleOp, clk, rst, seqDyn,
                             seqMux, opCE)))
        return failure();
      // Forward at results to the caller's mapping via the at's yield.
      auto yieldOp = atOp.getYieldOp();
      for (auto [res, val] :
           llvm::zip(atOp.getResults(), yieldOp.getOperands())) {
        Value direct = mapping.lookup(val);
        mapping.map(res, direct);
        // An FWFT stream pop's result is the live beat only in its own
        // cycle; from the next one its readers take the pop's capture
        // register (see SeqDynCtx::fwftCaps), never the select.
        if (Operation *producer = valueProducer(val);
            producer && producer->getNumResults() == 1 && seqDyn &&
            seqDyn->fwftCaps)
          if (Value cap = seqDyn->fwftCaps->lookup(producer->getResult(0))) {
            held.push_back({res, offset, direct, cap});
            continue;
          }
        std::optional<unsigned> ready = readyCycle(res, val, atOp, offset);
        if (!ready || !isa<IntegerType>(direct.getType()))
          continue;
        Location loc = atOp.getLoc();
        auto name = builder.getStringAttr("frame_hold_" +
                                          std::to_string(frameHoldCounter++));
        Value captured = seq::CompRegClockEnabledOp::create(
            builder, loc, direct.getType(), direct, clk, cycleGates[*ready],
            name, rst, createZeroConstant(builder, loc, direct.getType()),
            /*initialValue=*/Value(), /*inner_sym=*/hw::InnerSymAttr());
        held.push_back({res, *ready, direct, captured});
      }
      continue;
    }
    // Frames should only contain `at` children and the terminator yield.
    return op.emitOpError(
        "LoopScheduleToFSM: unexpected op in frame body; expected only "
        "loopschedule.at and loopschedule.yield");
  }
  // The frame's results and iter_arg updates are sampled as the frame ends,
  // in its last cycle: a result ready in that cycle is read directly (its
  // capture latches at the same edge), any earlier one from its capture.
  readFrom(cycleGates.empty() ? 0 : cycleGates.size() - 1);
  return success();
}

//===----------------------------------------------------------------------===//
// Loop tree construction
//===----------------------------------------------------------------------===//

void LoopScheduleToFSMPass::buildLoopTree(
    LoopScheduleSequentialOp seqOp, LoopNode &node,
    const std::string &prefix, unsigned &loopCounter) {
  node.seqOp = seqOp;
  node.prefix = prefix;

  SmallVector<LoopScheduleFrameOp> frames;
  for (auto &op : seqOp.getScheduleBlock().getOperations())
    if (auto frameOp = dyn_cast<LoopScheduleFrameOp>(&op))
      frames.push_back(frameOp);

  node.frameLaunches.resize(frames.size());

  // Nested LoopInterface ops (seq/pipeline) are wrapped in
  // `loopschedule.launch` siblings of `at` ops inside the frame body.
  // Each launch contains exactly one child LoopInterface plus a yield.
  // Launches at different at-offsets run concurrently: each launch's
  // child_start pulse fires at FRAME_i_<atOffset>, and the frame's
  // single WAIT state waits for the AND of all latched child_dones.
  // Multiple launches at the same at-offset also run concurrently,
  // firing their start pulses in the same cycle.
  for (auto [frameIdx, frameOp] : llvm::enumerate(frames)) {
    auto launches = loopschedule::getLaunchOpsInOrder(frameOp);
    for (auto launch : launches) {
      Operation *child = nullptr;
      for (auto &op : launch.getBodyBlock().getOperations()) {
        if (isa<LoopScheduleYieldOp>(op))
          continue;
        child = &op;
        break;
      }
      if (!child)
        continue;
      LoopNode::LaunchSlot slot;
      if (auto childSeq = dyn_cast<LoopScheduleSequentialOp>(child)) {
        slot.childIdx = (int)node.children.size();
        node.children.emplace_back();
        std::string childPrefix =
            prefix + "_loop" + std::to_string(loopCounter++);
        buildLoopTree(childSeq, node.children.back(), childPrefix,
                       loopCounter);
      } else if (auto childPip = dyn_cast<LoopSchedulePipelineOp>(child)) {
        slot.pipIdx = (int)node.pipelineChildren.size();
        node.pipelineChildren.push_back(childPip);
      } else {
        continue;
      }
      if (auto launchAt = launch->getParentOfType<LoopScheduleAtOp>())
        slot.atOffset = (unsigned)launchAt.getOffset();
      node.frameLaunches[frameIdx].push_back(slot);
    }
  }
}

//===----------------------------------------------------------------------===//
// Captured value analysis
//===----------------------------------------------------------------------===//

/// Collect non-memref, non-constant values used inside seqOp but defined
/// outside it. These must become input ports on the child module.
static SmallVector<Value>
collectCapturedValues(LoopScheduleSequentialOp seqOp) {
  SetVector<Value> captured;
  auto processOperand = [&](Value operand) {
    if (isa<MemRefType>(operand.getType()))
      return;
    // Amc port-like values (results of an `amc.instance` or downstream port
    // composition ops) are threaded via `memrefArgs`, just like memrefs —
    // skip them so they don't also try to come in as plain scalar captures
    // (which would fail to resolve in the caller's `mapping`).
    if (isa<loopschedule::HandleType>(operand.getType()))
      return;
    if (auto *defOp = operand.getDefiningOp())
      if (defOp->getDialect() &&
          defOp->getDialect()->getNamespace() == "amc")
        return;
    // Skip values defined inside the seqOp.
    if (operand.getParentRegion() &&
        seqOp->isAncestor(operand.getParentRegion()->getParentOp()))
      return;
    // Skip constants — they will be cloned into the child module.
    if (auto *defOp = operand.getDefiningOp())
      if (defOp->hasTrait<OpTrait::ConstantLike>())
        return;
    captured.insert(operand);
  };
  // Process seqOp's own operands (init values).
  for (Value operand : seqOp->getOperands())
    processOperand(operand);
  // Walk ops inside the seqOp's regions.
  for (auto &region : seqOp->getRegions()) {
    region.walk([&](Operation *op) {
      for (Value operand : op->getOperands())
        processOperand(operand);
    });
  }
  return captured.takeVector();
}

/// Collect all constant-like ops referenced inside seqOp but defined outside.
static SmallVector<Operation *>
collectReferencedConstants(LoopScheduleSequentialOp seqOp) {
  SetVector<Operation *> constants;
  auto processOperand = [&](Value operand) {
    if (auto *defOp = operand.getDefiningOp()) {
      if (defOp->hasTrait<OpTrait::ConstantLike>() &&
          !seqOp->isAncestor(defOp))
        constants.insert(defOp);
    }
  };
  // Process seqOp's own operands (init values).
  for (Value operand : seqOp->getOperands())
    processOperand(operand);
  // Walk ops inside the seqOp's regions.
  for (auto &region : seqOp->getRegions()) {
    region.walk([&](Operation *op) {
      for (Value operand : op->getOperands())
        processOperand(operand);
    });
  }
  return constants.takeVector();
}

//===----------------------------------------------------------------------===//
// FSM machine creation
//===----------------------------------------------------------------------===//

/// Append a REGISTERED launch-arm output to a finished machine: an
/// `fsm.variable` (a register in the lowered machine, like first_iter)
/// updated on EVERY transition to `nextState == launchState`, and output
/// from every state. The result reads as a plain register Q at module
/// level — asserted exactly in `launchState`'s cycles, i.e. it EQUALS
/// the Moore child_start decode, but its cone starts at a flop instead
/// of the (Vivado-re-encoded) state vector. This is what lets pre-arm
/// issue in the launch cycle without putting a state decode on the
/// stage-0 clock-enable cone (the −164 ps vadd-class / −124 ps
/// matmul_tiled_n WNS regression of the combinational form; the
/// registered-control pattern is the same one Vitis's flow-control
/// delay pipes use). Hold cycles (a stalled launch state takes no
/// transition) keep the variable's value — matching the held Moore
/// decode exactly. Correct by construction: the updates enumerate the
/// same transition list the machine executes.
static void addRegisteredLaunchArm(fsm::MachineOp machine,
                                   StringRef launchState, StringRef armName) {
  auto *ctx = machine.getContext();
  auto i1 = IntegerType::get(ctx, 1);
  OpBuilder fb(ctx);
  fb.setInsertionPointToStart(&machine.getBody().front());
  Value trueVal = hw::ConstantOp::create(fb, machine.getLoc(), i1, 1);
  Value falseVal = hw::ConstantOp::create(fb, machine.getLoc(), i1, 0);
  auto armVar = fsm::VariableOp::create(fb, machine.getLoc(), i1,
                                        fb.getBoolAttr(false), armName);

  for (auto state : machine.getBody().getOps<fsm::StateOp>()) {
    auto outputOp =
        cast<fsm::OutputOp>(state.getOutput().front().getTerminator());
    outputOp->insertOperands(outputOp->getNumOperands(), {armVar});
    for (auto t : state.getTransitions().getOps<fsm::TransitionOp>()) {
      Block *ab = t.ensureAction(fb);
      fb.setInsertionPointToEnd(ab);
      fsm::UpdateOp::create(fb, machine.getLoc(), armVar,
                            t.getNextState() == launchState ? trueVal
                                                            : falseVal);
    }
  }

  auto oldType = machine.getFunctionType();
  SmallVector<Type> resTypes(oldType.getResults());
  resTypes.push_back(i1);
  machine.setFunctionTypeAttr(mlir::TypeAttr::get(
      FunctionType::get(ctx, oldType.getInputs(), resTypes)));
  SmallVector<Attribute> resNames(machine.getResNamesAttr().getValue());
  resNames.push_back(StringAttr::get(ctx, armName));
  machine.setResNamesAttr(ArrayAttr::get(ctx, resNames));
}

fsm::MachineOp LoopScheduleToFSMPass::createSequentialFSM(
    OpBuilder &builder, Location loc, StringRef fsmName, unsigned numFrames,
    ArrayRef<unsigned> waitFrameIndices,
    ArrayRef<unsigned> launchAtOffsets,
    ArrayRef<unsigned> launchStartOffsets,
    ArrayRef<unsigned> frameLatencies, bool foldLastFrame, bool condBypass,
    bool entryBypass, ArrayRef<bool> preArmLaunches) {
  auto *ctx = builder.getContext();
  auto i1 = builder.getI1Type();

  // Per-frame list of global wait-slot indices. A frame can hold multiple
  // launches; `waitFrameIndices` has one entry per launch and multiple
  // entries for the same frame index represent launches that run
  // concurrently at their respective `launchAtOffsets[j]` cycle.
  SmallVector<SmallVector<int>> frameWaitIdx(numFrames);
  for (auto [j, i] : llvm::enumerate(waitFrameIndices)) {
    assert(i < numFrames && "wait frame index out of range");
    frameWaitIdx[i].push_back((int)j);
  }
  // Verify non-descending frame order; within a frame, launches may
  // appear at arbitrary at-offsets (ordering is by at-offset inside the
  // per-frame state chain).
  for (unsigned k = 1; k < waitFrameIndices.size(); ++k)
    assert(waitFrameIndices[k - 1] <= waitFrameIndices[k] &&
           "waitFrameIndices must be sorted non-descending");
  assert(launchAtOffsets.size() == waitFrameIndices.size() &&
         "launchAtOffsets must have one entry per launch");
  assert(launchStartOffsets.size() == launchAtOffsets.size() &&
         "launchStartOffsets must have one entry per launch");
  for (unsigned j = 0; j < launchAtOffsets.size(); ++j)
    assert(launchStartOffsets[j] <= launchAtOffsets[j] &&
           "a launch may only start EARLIER than its scheduled at-offset");

  unsigned numWaits = waitFrameIndices.size();

  // A folded last frame (pure-comb iter_arg advance — see the fold
  // predicate in lowerLoopNodeAsModule) gets no FSM states: its ops are
  // combinational into the iter_arg registers' D inputs, so iter_advance
  // simply fires one frame earlier. Its frame_active_<i> output is still
  // declared (keeping the wrapper's result indexing intact) but is never
  // driven high.
  unsigned numStateFrames = foldLastFrame ? numFrames - 1 : numFrames;
  assert(numStateFrames >= 1 && "folded loop must keep at least one frame");

  // Normalize frameLatencies — default 1 per frame. Extend each
  // wait-frame's latency so it covers the latest launch's at-offset
  // (child_start pulses at FRAME_i_<atOffset>, which must exist).
  SmallVector<unsigned> frameLats(numFrames, 1);
  for (unsigned i = 0; i < numFrames && i < frameLatencies.size(); ++i)
    frameLats[i] = std::max(frameLatencies[i], 1u);
  for (unsigned i = 0; i < numFrames; ++i) {
    for (int j : frameWaitIdx[i])
      frameLats[i] = std::max(frameLats[i],
                              launchAtOffsets[(unsigned)j] + 1);
  }
  assert((!foldLastFrame || (frameWaitIdx[numFrames - 1].empty() &&
                             frameLats[numFrames - 1] == 1)) &&
         "folded last frame must be launch-free and single-cycle");

  // Compute the per-frame base index in the "frame_cycle" output region.
  // Frames with latency > 1 contribute L_i outputs; single-cycle frames
  // contribute 0 (their per-cycle gate is the frame_active_i output).
  SmallVector<int> cycleOutBase(numFrames, -1);
  unsigned totalCycleOuts = 0;
  for (unsigned i = 0; i < numFrames; ++i) {
    if (frameLats[i] > 1) {
      cycleOutBase[i] = (int)totalCycleOuts;
      totalCycleOuts += frameLats[i];
    }
  }

  // Inputs: start, cond, cond_next, child_done_0..C-1, stall.
  // `cond_next` is the loop condition evaluated on the iter_args' NEXT
  // values (the feedback wires that latch on the iteration-advance edge).
  // With condBypass the last state loops back directly to FRAME_0 /
  // DONE on it, skipping the per-iteration COND state; without the
  // bypass the wrapper drives it with constant 0 and it is unused.
  // `stall` freezes the frame-state machinery: transitions between frame
  // cycle states (and out of WAIT) hold while it is high. It is the
  // OR of the per-dynamic-access ready/done stall terms computed in the
  // module body (low whenever no frame is active, so IDLE/COND/DONE need
  // no guard).
  SmallVector<Type> inputTypes;
  inputTypes.push_back(i1); // start
  inputTypes.push_back(i1); // cond
  inputTypes.push_back(i1); // cond_next
  for (unsigned j = 0; j < numWaits; ++j)
    inputTypes.push_back(i1); // child_done_j
  inputTypes.push_back(i1);   // stall

  // Outputs: done, first_iter, iter_advance,
  //          frame_active_0..N-1,
  //          child_start_0..C-1, child_active_0..C-1, post_active_0..C-1,
  //          frame_cycle_<i>_<c>... (one per multi-cycle frame's sub-cycle).
  // child_start_j  : 1-cycle pulse in FRAME_<wait_frame_j>; drives child start.
  // child_active_j : high while child j is producing on the wires
  //                  (in FRAME_<wait_frame_j> launch AND throughout WAIT_<...>).
  //                  Used to mux child j's mem ports out of the parent module.
  // post_active_j  : high in POST_<wait_frame_j> (parent's post-child phase).
  // frame_cycle_<i>_<c> : high in the c-th sub-state of FRAME_<i>; only
  //                       emitted for frames with latency > 1.
  unsigned numOutputs = 3 + numFrames + 3 * numWaits + totalCycleOuts;
  SmallVector<Type> outTypes(numOutputs, i1);

  auto funcType = FunctionType::get(ctx, inputTypes, outTypes);
  auto machine =
      fsm::MachineOp::create(builder, loc, fsmName, "IDLE", funcType);

  SmallVector<Attribute> argNames;
  argNames.push_back(builder.getStringAttr("start"));
  argNames.push_back(builder.getStringAttr("cond"));
  argNames.push_back(builder.getStringAttr("cond_next"));
  for (unsigned j = 0; j < numWaits; ++j)
    argNames.push_back(
        builder.getStringAttr("child_done_" + std::to_string(j)));
  argNames.push_back(builder.getStringAttr("stall"));
  machine.setArgNamesAttr(builder.getArrayAttr(argNames));

  SmallVector<Attribute> resNames;
  resNames.push_back(builder.getStringAttr("done"));
  resNames.push_back(builder.getStringAttr("first_iter"));
  resNames.push_back(builder.getStringAttr("iter_advance"));
  for (unsigned i = 0; i < numFrames; ++i)
    resNames.push_back(
        builder.getStringAttr("frame_active_" + std::to_string(i)));
  for (unsigned j = 0; j < numWaits; ++j)
    resNames.push_back(
        builder.getStringAttr("child_start_" + std::to_string(j)));
  for (unsigned j = 0; j < numWaits; ++j)
    resNames.push_back(
        builder.getStringAttr("child_active_" + std::to_string(j)));
  for (unsigned j = 0; j < numWaits; ++j)
    resNames.push_back(
        builder.getStringAttr("post_active_" + std::to_string(j)));
  for (unsigned i = 0; i < numFrames; ++i) {
    if (cycleOutBase[i] < 0)
      continue;
    for (unsigned c = 0; c < frameLats[i]; ++c)
      resNames.push_back(builder.getStringAttr(
          "frame_cycle_" + std::to_string(i) + "_" + std::to_string(c)));
  }
  machine.setResNamesAttr(builder.getArrayAttr(resNames));

  OpBuilder fb(ctx);
  fb.setInsertionPointToEnd(&machine.getBody().front());

  Value trueVal = hw::ConstantOp::create(fb, loc, i1, 1);
  Value falseVal = hw::ConstantOp::create(fb, loc, i1, 0);
  auto fiVar = fsm::VariableOp::create(
      fb, loc, i1, fb.getBoolAttr(true), "first_iter");

  // Helper: build output vector. Each of the launch-indexed argument lists
  // (child_start, child_active, post_active) selects which global launch
  // indices should be driven high in this state.
  //   activeFrame         : index of frame_active to drive high (-1 = none)
  //   activeChildStarts   : launch indices whose child_start pulses
  //   activeLive          : launch indices whose child_active is high
  //   activePosts         : launch indices whose post_active is high
  //   cycleFrame, cycleIdx: if cycleFrame >= 0 drives
  //                         frame_cycle_<cycleFrame>_<cycleIdx>
  auto buildOutSets = [&](Value done, bool iterAdv, int activeFrame,
                          ArrayRef<unsigned> activeChildStarts,
                          ArrayRef<unsigned> activeLive,
                          ArrayRef<unsigned> activePosts,
                          int cycleFrame = -1,
                          int cycleIdx = -1) -> SmallVector<Value> {
    SmallVector<Value> v;
    v.push_back(done);
    v.push_back(fiVar);
    v.push_back(iterAdv ? trueVal : falseVal);
    for (unsigned i = 0; i < numFrames; ++i)
      v.push_back((int)i == activeFrame ? trueVal : falseVal);
    for (unsigned j = 0; j < numWaits; ++j)
      v.push_back(llvm::is_contained(activeChildStarts, j) ? trueVal
                                                           : falseVal);
    for (unsigned j = 0; j < numWaits; ++j)
      v.push_back(llvm::is_contained(activeLive, j) ? trueVal : falseVal);
    for (unsigned j = 0; j < numWaits; ++j)
      v.push_back(llvm::is_contained(activePosts, j) ? trueVal : falseVal);
    for (unsigned i = 0; i < numFrames; ++i) {
      if (cycleOutBase[i] < 0)
        continue;
      for (unsigned c = 0; c < frameLats[i]; ++c) {
        bool on = ((int)i == cycleFrame) && ((int)c == cycleIdx);
        v.push_back(on ? trueVal : falseVal);
      }
    }
    return v;
  };
  // Convenience single-index wrapper (negative = empty).
  auto buildOut = [&](Value done, bool iterAdv, int activeFrame,
                      int activeChild, int activeLive,
                      int activePost, int cycleFrame = -1,
                      int cycleIdx = -1) -> SmallVector<Value> {
    SmallVector<unsigned> starts, lives, posts;
    if (activeChild >= 0) starts.push_back((unsigned)activeChild);
    if (activeLive >= 0)  lives.push_back((unsigned)activeLive);
    if (activePost >= 0)  posts.push_back((unsigned)activePost);
    return buildOutSets(done, iterAdv, activeFrame, starts, lives, posts,
                        cycleFrame, cycleIdx);
  };

  // State-name helpers. Every frame has L_i cycle states plus (if it
  // has launches) a single shared WAIT_i and POST_i. Single-cycle
  // frames name their sole cycle state FRAME_i (no suffix); multi-cycle
  // frames use FRAME_i_<c>.
  auto frameStateName = [&](unsigned i, unsigned c) -> std::string {
    if (frameLats[i] <= 1)
      return "FRAME_" + std::to_string(i);
    return "FRAME_" + std::to_string(i) + "_" + std::to_string(c);
  };
  auto waitStateName = [&](unsigned i) -> std::string {
    return "WAIT_" + std::to_string(i);
  };

  // --- IDLE ---
  // IDLE (and, with the bypass, DONE) outputs first_iter = the START
  // input rather than the first_iter variable: the iter_arg registers'
  // clock-enable includes first_iter, so the inits latch exactly on the
  // start cycle, and the wrapper's cond input — which reads the
  // iter_args through the first_iter mux — is automatically evaluated
  // over the inits while start is high. With condBypass that lets IDLE
  // jump straight into FRAME_0 (or DONE for a zero-trip run), skipping
  // the entry COND state entirely; COND then has no predecessors and is
  // not emitted.
  auto entryOut = [&]() -> SmallVector<Value> {
    SmallVector<Value> v = buildOut(falseVal, false, -1, -1, -1, -1);
    v[1] = machine.getArgument(0); // first_iter = start
    return v;
  };
  assert(!entryBypass || condBypass);
  auto emitEntryTransitions = [&](Block *tb) {
    fb.setInsertionPointToEnd(tb);
    if (!entryBypass) {
      fsm::TransitionOp::create(
          fb, loc, StringRef("COND"),
          [&]() { fsm::ReturnOp::create(fb, loc, machine.getArgument(0)); },
          [&]() { fsm::UpdateOp::create(fb, loc, fiVar, trueVal); });
      return;
    }
    fsm::TransitionOp::create(
        fb, loc, StringRef(frameStateName(0, 0)),
        [&]() {
          Value g = comb::AndOp::create(fb, loc, machine.getArgument(0),
                                        machine.getArgument(1));
          fsm::ReturnOp::create(fb, loc, g);
        },
        [&]() { fsm::UpdateOp::create(fb, loc, fiVar, falseVal); });
    // Zero-trip run: report done without entering the body.
    fsm::TransitionOp::create(
        fb, loc, StringRef("DONE"),
        [&]() { fsm::ReturnOp::create(fb, loc, machine.getArgument(0)); },
        []() {});
  };
  {
    auto st = fsm::StateOp::create(fb, loc, "IDLE");
    Block *ob = st.ensureOutput(fb);
    ob->getTerminator()->erase();
    fb.setInsertionPointToEnd(ob);
    fsm::OutputOp::create(fb, loc, entryOut());
    emitEntryTransitions(&st.getTransitions().front());
  }
  fb.setInsertionPointToEnd(&machine.getBody().front());

  // --- COND ---
  if (!entryBypass) {
    auto st = fsm::StateOp::create(fb, loc, "COND");
    Block *ob = st.ensureOutput(fb);
    ob->getTerminator()->erase();
    fb.setInsertionPointToEnd(ob);
    fsm::OutputOp::create(fb, loc, buildOut(falseVal, false, -1, -1, -1, -1));
    Block *tb = &st.getTransitions().front();
    fb.setInsertionPointToEnd(tb);
    fsm::TransitionOp::create(
        fb, loc, StringRef(frameStateName(0, 0)),
        [&]() { fsm::ReturnOp::create(fb, loc, machine.getArgument(1)); },
        [&]() { fsm::UpdateOp::create(fb, loc, fiVar, falseVal); });
    fsm::TransitionOp::create(fb, loc, StringRef("DONE"));
  }
  fb.setInsertionPointToEnd(&machine.getBody().front());

  Value condNextArg = machine.getArgument(2);
  Value stallArg = machine.getArgument(3 + numWaits);
  // Guard body returning !stall — frame-state transitions hold under stall
  // (fsm.machine stays in the current state when no guard is true).
  auto notStallGuard = [&]() {
    Value ns = comb::createOrFoldNot(fb, loc, stallArg);
    fsm::ReturnOp::create(fb, loc, ns);
  };

  // Helper: emit the last frame's exit transitions. `extraGuard` (may be
  // null) is ANDed into every guard alongside !stall — the WAIT exit
  // passes its all-child-dones term through it.
  //
  // Without condBypass we go back to COND so the condition is evaluated
  // with the UPDATED iter_args (the iter_arg register latches on the
  // clock edge leaving the last frame). Checking `cond` at the last
  // frame instead would race: the register hasn't updated yet, so cond
  // still reflects the OLD iter_args — producing one extra spurious
  // iteration.
  //
  // With condBypass the wrapper evaluates the condition on the
  // registers' D wires (`cond_next`), which is exactly the value the
  // iter_args latch on this edge — so we can skip COND and loop straight
  // back into FRAME_0 (or leave to DONE), saving one cycle per
  // iteration. COND remains for loop entry from IDLE.
  auto emitLastFrameTransition = [&](Block *tb,
                                     llvm::function_ref<Value()> extraGuard) {
    fb.setInsertionPointToEnd(tb);
    auto guardWith = [&](bool negateCondNext, bool useCondNext) {
      return [&, negateCondNext, useCondNext]() {
        Value g = comb::createOrFoldNot(fb, loc, stallArg);
        if (extraGuard)
          g = comb::AndOp::create(fb, loc, g, extraGuard());
        if (useCondNext) {
          Value cn = negateCondNext
                         ? comb::createOrFoldNot(fb, loc, condNextArg)
                         : condNextArg;
          g = comb::AndOp::create(fb, loc, g, cn);
        }
        fsm::ReturnOp::create(fb, loc, g);
      };
    };
    if (!condBypass) {
      fsm::TransitionOp::create(fb, loc, StringRef("COND"),
                                guardWith(false, false), []() {});
      return;
    }
    fsm::TransitionOp::create(fb, loc, StringRef(frameStateName(0, 0)),
                              guardWith(false, true), []() {});
    fsm::TransitionOp::create(fb, loc, StringRef("DONE"),
                              guardWith(true, true), []() {});
  };

  // --- FRAME_i cycle states (+ WAIT_i/POST_i for frames with launches) ---
  //
  // Every frame emits L_i sequential states FRAME_i_0 → FRAME_i_1 →
  // ... → FRAME_i_{L-1}. At cycle c:
  //   - any launch j with atOffset == c pulses child_start_j
  //   - any launch j with atOffset <= c has child_active_j high
  //   - static at-K ops use frame_cycle_i_K as their gate
  //
  // If the frame has launches, the last cycle state transitions to a
  // single WAIT_i (guarded on the AND of all latched child_dones in
  // this frame — latching is done in the hardware wrapper), and WAIT_i
  // exits directly into the next frame (or COND for the last frame).
  // Otherwise the last cycle state transitions directly to the next
  // frame (or COND for the last frame).
  //
  // iter_advance fires in the last cycle state of the last frame when
  // it has no launches. When the last frame ends in a WAIT there is no
  // state left to host a Moore iter_advance (held high across a
  // multi-cycle WAIT it would re-latch the iter_args every cycle), so
  // the WRAPPER computes the advance clock-enable from the WAIT exit
  // condition itself (in-WAIT AND all child dones — see
  // lowerLoopNodeAsModule).
  //
  // Multiple launches in the same frame run concurrently: each fires
  // its start pulse at its own atOffset, and the single WAIT waits for
  // all of them to finish. Launches at the same atOffset fire in the
  // same cycle.
  for (unsigned i = 0; i < numStateFrames; ++i) {
    bool isLast = (i + 1 == numStateFrames);
    unsigned L = frameLats[i];
    bool frameHasLaunch = !frameWaitIdx[i].empty();

    // Precompute per-cycle start/live lists for this frame.
    // frameWaitIdx[i] holds global launch indices for launches in frame i;
    // launchStartOffsets[j] is the cycle where launch j's child_start
    // pulses (<= its scheduled at-offset — the early-start peephole).
    SmallVector<SmallVector<unsigned>> startsPerCycle(L);
    SmallVector<SmallVector<unsigned>> livesPerCycle(L);
    for (int j : frameWaitIdx[i]) {
      unsigned o = launchStartOffsets[(unsigned)j];
      if (o < L)
        startsPerCycle[o].push_back((unsigned)j);
      for (unsigned c = o; c < L; ++c)
        livesPerCycle[c].push_back((unsigned)j);
    }
    SmallVector<unsigned> allLaunches;
    for (int j : frameWaitIdx[i])
      allLaunches.push_back((unsigned)j);

    std::string leaveTargetName =
        isLast ? std::string("COND") : frameStateName(i + 1, 0);

    // Emit L cycle states.
    for (unsigned c = 0; c < L; ++c) {
      bool isLastCycle = (c + 1 == L);
      std::string stateName = frameStateName(i, c);
      // iter_advance fires in the LAST cycle of the LAST frame only
      // when the frame has no launches. If the frame has launches,
      // iter_advance fires in POST_i instead (so the iter_arg register
      // latches the final frame result produced via the await region).
      bool iterAdv = isLast && isLastCycle && !frameHasLaunch;

      auto st = fsm::StateOp::create(fb, loc, stateName);
      Block *ob = st.ensureOutput(fb);
      ob->getTerminator()->erase();
      fb.setInsertionPointToEnd(ob);
      // frame_active_<i> is high during every cycle state of frame i,
      // whether or not the frame has launches. This lets the per-frame
      // merge mux keep driving the frame's contributed memory address
      // while the launch's cycle hasn't arrived yet (e.g. a load at
      // at-0 inside a frame whose launch fires at at-1 needs its
      // address held through cycles 0..1 so the memory's 1-cycle-
      // latency read-register produces the right value when the
      // pipeline consumes it).
      fsm::OutputOp::create(
          fb, loc,
          buildOutSets(falseVal, iterAdv, /*activeFrame=*/(int)i,
                       /*activeChildStarts=*/startsPerCycle[c],
                       /*activeLive=*/livesPerCycle[c],
                       /*activePosts=*/{},
                       /*cycleFrame=*/cycleOutBase[i] >= 0 ? (int)i : -1,
                       /*cycleIdx=*/cycleOutBase[i] >= 0 ? (int)c : -1));
      Block *tb = &st.getTransitions().front();
      fb.setInsertionPointToEnd(tb);
      if (!isLastCycle) {
        fsm::TransitionOp::create(fb, loc,
                                  StringRef(frameStateName(i, c + 1)),
                                  notStallGuard, []() {});
      } else if (frameHasLaunch) {
        fsm::TransitionOp::create(fb, loc, StringRef(waitStateName(i)),
                                  notStallGuard, []() {});
      } else if (isLast) {
        emitLastFrameTransition(tb, nullptr);
      } else {
        fsm::TransitionOp::create(fb, loc, StringRef(leaveTargetName),
                                  notStallGuard, []() {});
      }
      fb.setInsertionPointToEnd(&machine.getBody().front());
    }

    if (!frameHasLaunch)
      continue;

    // WAIT_i: hold while any launch is still running. child_active_j
    // stays high for every launch in this frame. Transition guard: AND
    // of all (hardware-latched) child_dones for launches in this
    // frame. The wrapper feeds a latched signal into child_done_<j> so
    // that a launch which finished early still reports done while WAIT
    // is sampling. WAIT exits directly into the next frame (or COND for
    // the last frame — the iter_arg latch enable is computed in the
    // wrapper from this same exit condition, see lowerLoopNodeAsModule);
    // there is no POST settle state.
    {
      auto wSt = fsm::StateOp::create(fb, loc, waitStateName(i));
      Block *ob = wSt.ensureOutput(fb);
      ob->getTerminator()->erase();
      fb.setInsertionPointToEnd(ob);
      fsm::OutputOp::create(
          fb, loc,
          buildOutSets(falseVal, /*iterAdv=*/false, /*activeFrame=*/-1,
                       /*activeChildStarts=*/{},
                       /*activeLive=*/allLaunches,
                       /*activePosts=*/{}));
      Block *tb = &wSt.getTransitions().front();
      fb.setInsertionPointToEnd(tb);
      // AND of child_done_<j> for every launch in this frame (!stall is
      // added by the transition emitters; access stall terms are
      // frame-gated so it rarely binds in WAIT).
      auto allDonesGuard = [&]() -> Value {
        Value guard;
        for (int j : frameWaitIdx[i]) {
          Value done = machine.getArgument(3 + (unsigned)j);
          guard = guard ? comb::AndOp::create(fb, loc, guard, done)
                        : done;
        }
        return guard;
      };
      if (isLast) {
        emitLastFrameTransition(tb, allDonesGuard);
      } else {
        fsm::TransitionOp::create(
            fb, loc, StringRef(leaveTargetName),
            [&]() {
              Value guard = allDonesGuard();
              Value ns = comb::createOrFoldNot(fb, loc, stallArg);
              guard =
                  guard ? comb::AndOp::create(fb, loc, guard, ns) : ns;
              fsm::ReturnOp::create(fb, loc, guard);
            },
            []() {});
      }
      fb.setInsertionPointToEnd(&machine.getBody().front());
    }
  }

  // --- DONE ---
  {
    auto st = fsm::StateOp::create(fb, loc, "DONE");
    Block *ob = st.ensureOutput(fb);
    ob->getTerminator()->erase();
    fb.setInsertionPointToEnd(ob);
    SmallVector<Value> v = buildOut(trueVal, false, -1, -1, -1, -1);
    if (condBypass)
      v[1] = machine.getArgument(0); // first_iter = start (re-entry latch)
    fsm::OutputOp::create(fb, loc, v);
    Block *tb = &st.getTransitions().front();
    fb.setInsertionPointToEnd(tb);
    if (condBypass) {
      // With the early-done cut-through the parent's WAIT exits on our
      // final advance edge — its next start pulse lands while we are
      // still transiting DONE→IDLE, so DONE must accept start exactly
      // like IDLE. A zero-trip re-entry holds DONE (done stays high for
      // the new invocation).
      fsm::TransitionOp::create(
          fb, loc, StringRef(frameStateName(0, 0)),
          [&]() {
            Value g = comb::AndOp::create(fb, loc, machine.getArgument(0),
                                          machine.getArgument(1));
            fsm::ReturnOp::create(fb, loc, g);
          },
          [&]() { fsm::UpdateOp::create(fb, loc, fiVar, falseVal); });
      fsm::TransitionOp::create(
          fb, loc, StringRef("DONE"),
          [&]() { fsm::ReturnOp::create(fb, loc, machine.getArgument(0)); },
          []() {});
    }
    fsm::TransitionOp::create(fb, loc, StringRef("IDLE"));
  }
  fb.setInsertionPointToEnd(&machine.getBody().front());

  // Registered launch arms for the pre-armed launches (see the helper):
  // one extra output per pre-armed launch, appended in launch order,
  // each equal to its child_start_<j> decode but read as a register Q.
  for (auto [j, pa] : llvm::enumerate(preArmLaunches))
    if (pa)
      addRegisteredLaunchArm(machine,
                             frameStateName(waitFrameIndices[j],
                                            launchStartOffsets[j]),
                             "issue_arm_" + std::to_string(j));

  return machine;
}


//===----------------------------------------------------------------------===//
// One machine per function: inline sequential levels as states
//===----------------------------------------------------------------------===//

void LoopScheduleToFSMPass::UnifiedFsmCtx::emitState(
    StringRef name, ArrayRef<std::pair<unsigned, Value>> assigns,
    llvm::function_ref<void(Block *)> transitions) {
  fb.setInsertionPointToEnd(&machine.getBody().front());
  auto st = fsm::StateOp::create(fb, loc, name);
  Block *ob = st.ensureOutput(fb);
  ob->getTerminator()->erase();
  fb.setInsertionPointToEnd(ob);
  SmallVector<Value> v(numOutputs, falseVal);
  for (auto &kv : assigns)
    v[kv.first] = kv.second;
  fsm::OutputOp::create(fb, loc, v);
  if (transitions)
    transitions(&st.getTransitions().front());
  fb.setInsertionPointToEnd(&machine.getBody().front());
}

LogicalResult LoopScheduleToFSMPass::planInlineLevel(const LoopNode &node,
                                                     LevelPlan &plan) {
  plan.node = &node;
  if (failed(analyzeLoopNode(node, plan.info)))
    return failure();
  plan.children.clear();
  plan.children.resize(plan.info.numWaits);
  for (unsigned i = 0; i < plan.info.numFrames; ++i) {
    auto &slots = node.frameLaunches[i];
    for (auto [k, slot] : llvm::enumerate(slots)) {
      if (slot.childIdx < 0)
        continue; // pipeline: stays a wait slot
      unsigned j = (unsigned)plan.info.frameWaitIdx[i][k];
      const LoopNode &child = node.children[slot.childIdx];
      // A sequential child inlines only when the machine can BE the
      // child: solo launch in its frame, fired at the frame's last cycle
      // (otherwise the parent frame's remaining cycles would run
      // concurrently with the child — one machine cannot be in two
      // states), and not explicitly outlined.
      bool solo = slots.size() == 1;
      bool lastCycle = plan.info.launchStartOffsets[j] + 1 ==
                       plan.info.frameLatencies[i];
      bool forced =
          child.seqOp->getParentOfType<loopschedule::LoopScheduleOutlineOp>() !=
          nullptr;
      if (!solo || !lastCycle || forced) {
        ++numAutoOutlined;
        LLVM_DEBUG(llvm::dbgs()
                   << "[unified-fsm] outlining " << child.prefix << ": "
                   << (forced ? "explicit loopschedule.outline"
                       : !solo ? "concurrent siblings in one frame"
                               : "launch before the frame's last cycle")
                   << "\n");
        continue;
      }
      auto childPlan = std::make_unique<LevelPlan>();
      if (failed(planInlineLevel(child, *childPlan)))
        return failure();
      plan.children[j] = std::move(childPlan);
    }
  }
  return success();
}

void LoopScheduleToFSMPass::layoutLevel(LevelPlan &plan, OpBuilder &b,
                                        SmallVectorImpl<Attribute> &argNames,
                                        SmallVectorImpl<Attribute> &resNames,
                                        unsigned &numInputs,
                                        unsigned &numOutputs) {
  StringRef pfx = plan.node->prefix;
  auto arg = [&](const Twine &n) {
    argNames.push_back(b.getStringAttr(pfx + "_" + n.str()));
    return numInputs++;
  };
  auto res = [&](const Twine &n) {
    resNames.push_back(b.getStringAttr(pfx + "_" + n.str()));
    return numOutputs++;
  };
  auto &sl = plan.slots;
  if (plan.info.entryBypass)
    sl.inCondEntry = (int)arg("cond_entry");
  else
    sl.inCond = (int)arg("cond");
  sl.inCondNext = arg("cond_next");
  sl.inChildDone.assign(plan.info.numWaits, -1);
  for (unsigned j = 0; j < plan.info.numWaits; ++j)
    if (!plan.children[j])
      sl.inChildDone[j] = (int)arg("child_done_" + Twine(j));
  sl.inStall = arg("stall");
  unsigned numStateFrames = plan.info.foldLastFrame ? plan.info.numFrames - 1
                                                    : plan.info.numFrames;
  sl.inCycleStall.assign(plan.info.numFrames, {});
  for (unsigned i = 0; i < plan.info.numFrames; ++i) {
    auto &stalls = plan.info.frameCycleStall[i];
    sl.inCycleStall[i].assign(stalls.size(), -1);
    if (i >= numStateFrames)
      continue;
    for (unsigned c = 0; c < stalls.size(); ++c)
      if (stalls[c])
        sl.inCycleStall[i][c] = (int)arg("stall_" + Twine(i) + "_" + Twine(c));
  }
  sl.outFirstIter = res("first_iter");
  sl.outIterAdvance = res("iter_advance");
  sl.outCondActive = plan.info.entryBypass ? -1 : (int)res("cond_active");
  sl.outFrameActiveBase = numOutputs;
  for (unsigned i = 0; i < plan.info.numFrames; ++i)
    res("frame_active_" + Twine(i));
  sl.outChildStartBase = numOutputs;
  for (unsigned j = 0; j < plan.info.numWaits; ++j)
    res("child_start_" + Twine(j));
  sl.outChildActiveBase = numOutputs;
  for (unsigned j = 0; j < plan.info.numWaits; ++j)
    res("child_active_" + Twine(j));
  sl.outCycleBase = plan.info.totalCycleOuts ? (int)numOutputs : -1;
  for (unsigned i = 0; i < plan.info.numFrames; ++i)
    if (plan.info.frameCycleOutBase[i] >= 0)
      for (unsigned c = 0; c < plan.info.frameLatencies[i]; ++c)
        res("frame_cycle_" + Twine(i) + "_" + Twine(c));
  sl.outIssueArm.assign(plan.info.numWaits, -1);
  for (auto &child : plan.children)
    if (child)
      layoutLevel(*child, b, argNames, resNames, numInputs, numOutputs);
}

/// State-name helpers shared by emission and the wrapper (the names are
/// the contract between them).
static std::string levelFrameStateName(StringRef pfx,
                                       ArrayRef<unsigned> frameLats,
                                       unsigned i, unsigned c) {
  std::string base = (pfx + "_FRAME_" + Twine(i)).str();
  if (frameLats[i] <= 1)
    return base;
  return base + "_" + std::to_string(c);
}

void LoopScheduleToFSMPass::emitLevelEntry(
    UnifiedFsmCtx &ctx, LevelPlan &plan, Block *tb,
    llvm::function_ref<Value(OpBuilder &, Location)> extraGuard,
    const ExitConts &exits) {
  OpBuilder &fb = ctx.fb;
  Location loc = ctx.loc;
  StringRef pfx = plan.node->prefix;
  Value condArg = ctx.machine.getArgument(
      plan.info.entryBypass ? (unsigned)plan.slots.inCondEntry
                            : (unsigned)plan.slots.inCond);
  fb.setInsertionPointToEnd(tb);
  auto composeGuard = [&](ArrayRef<Value> terms) -> Value {
    Value g;
    for (Value t : terms)
      if (t)
        g = g ? comb::AndOp::create(fb, loc, g, t).getResult() : t;
    return g;
  };
  if (!plan.info.entryBypass) {
    // Into the level's COND state; the condition decides there.
    fsm::TransitionOp::create(
        fb, loc, StringRef((pfx + "_COND").str()),
        [&]() {
          Value e = extraGuard ? extraGuard(fb, loc) : Value();
          fsm::ReturnOp::create(fb, loc,
                                e ? e : Value(ctx.trueVal));
        },
        [&]() { fsm::UpdateOp::create(fb, loc, plan.fiVar, ctx.trueVal); });
    return;
  }
  // Entry bypass: straight into FRAME_0 on cond; zero-trip takes the
  // exit continuations.
  fsm::TransitionOp::create(
      fb, loc,
      StringRef(levelFrameStateName(pfx, plan.info.frameLatencies, 0, 0)),
      [&]() {
        Value e = extraGuard ? extraGuard(fb, loc) : Value();
        fsm::ReturnOp::create(fb, loc, composeGuard({e, condArg}));
      },
      [&]() { fsm::UpdateOp::create(fb, loc, plan.fiVar, ctx.falseVal); });
  Value notCond = comb::createOrFoldNot(fb, loc, condArg);
  for (const ExitCont &ec : exits) {
    fsm::TransitionOp::create(
        fb, loc, StringRef(ec.target),
        [&]() {
          Value e = extraGuard ? extraGuard(fb, loc) : Value();
          Value g = ec.guard ? ec.guard(fb, loc) : Value();
          fsm::ReturnOp::create(fb, loc, composeGuard({e, notCond, g}));
        },
        []() {});
    // Re-establish insertion after nested builders.
    fb.setInsertionPointToEnd(tb);
  }
}

void LoopScheduleToFSMPass::emitLevelStates(UnifiedFsmCtx &ctx,
                                            LevelPlan &plan,
                                            ArrayRef<unsigned> spanSlots,
                                            const ExitConts &exits) {
  OpBuilder &fb = ctx.fb;
  Location loc = ctx.loc;
  StringRef pfx = plan.node->prefix;
  const LoopNodeInfo &info = plan.info;
  const LevelSlots &sl = plan.slots;
  Value condArg =
      sl.inCond >= 0 ? ctx.machine.getArgument((unsigned)sl.inCond) : Value();
  Value condNextArg = ctx.machine.getArgument(sl.inCondNext);
  Value stallArg = ctx.machine.getArgument(sl.inStall);

  unsigned numStateFrames =
      info.foldLastFrame ? info.numFrames - 1 : info.numFrames;
  auto frameName = [&](unsigned i, unsigned c) {
    return levelFrameStateName(pfx, info.frameLatencies, i, c);
  };
  auto waitName = [&](unsigned i) {
    return (pfx + "_WAIT_" + Twine(i)).str();
  };

  // Base assignments common to every state of the level: the span slots
  // (ancestors' child_active, the function's frame_running) and the
  // level's own first_iter. The level's first_iter variable is high only in
  // COND: entering a frame clears it, and only entering COND sets it. Its
  // other states drive a constant rather than the variable, so the output
  // decodes from the few states where it can be high (the launcher, COND)
  // instead of from every state of the level.
  auto baseAssigns = [&](bool inCond = false) {
    SmallVector<std::pair<unsigned, Value>> a;
    for (unsigned s : spanSlots)
      a.push_back({s, ctx.trueVal});
    a.push_back({sl.outFirstIter, inCond ? plan.fiVar : ctx.falseVal});
    return a;
  };

  // The stall of the state being emitted: a frame cycle with a dynamic
  // access waits on its own input, every other state on the level's. A
  // guard built later (an exit continuation) captures the one current
  // where it was made.
  Value curStall = stallArg;
  auto notStallOf = [&](OpBuilder &b, Location l) {
    return comb::createOrFoldNot(b, l, curStall);
  };
  auto composeGuard = [&](OpBuilder &b, Location l,
                          ArrayRef<Value> terms) -> Value {
    Value g;
    for (Value t : terms)
      if (t)
        g = g ? comb::AndOp::create(b, l, g, t).getResult() : t;
    return g;
  };

  // Continuations for "the level's LAST state-frame completed": loop
  // back, or leave through `exits`. Every arm carries the level's
  // !stall; the caller's exit guards compose on top.
  auto loopBackConts = [&]() -> ExitConts {
    ExitConts conts;
    Value st = curStall;
    if (!info.condBypass) {
      conts.push_back({(pfx + "_COND").str(),
                       [st](OpBuilder &b, Location l) -> Value {
                         return comb::createOrFoldNot(b, l, st);
                       }});
      return conts;
    }
    conts.push_back({frameName(0, 0),
                     [&, st, condNextArg](OpBuilder &b, Location l) -> Value {
                       return composeGuard(
                           b, l,
                           {comb::createOrFoldNot(b, l, st), condNextArg});
                     }});
    for (const ExitCont &ec : exits) {
      auto ecGuard = ec.guard;
      conts.push_back(
          {ec.target, [&, st, condNextArg, ecGuard](OpBuilder &b,
                                                    Location l) -> Value {
             Value ncn = comb::createOrFoldNot(b, l, condNextArg);
             Value g = ecGuard ? ecGuard(b, l) : Value();
             return composeGuard(b, l,
                                 {comb::createOrFoldNot(b, l, st), ncn, g});
           }});
    }
    return conts;
  };

  // --- COND (only without the entry bypass) ---
  if (!info.entryBypass) {
    auto a = baseAssigns(/*inCond=*/true);
    a.push_back({(unsigned)sl.outCondActive, ctx.trueVal});
    ctx.emitState((pfx + "_COND").str(), a, [&](Block *tb) {
      fb.setInsertionPointToEnd(tb);
      fsm::TransitionOp::create(
          fb, loc, StringRef(frameName(0, 0)),
          [&]() { fsm::ReturnOp::create(fb, loc, condArg); },
          [&]() {
            fsm::UpdateOp::create(fb, loc, plan.fiVar, ctx.falseVal);
          });
      for (const ExitCont &ec : exits) {
        fsm::TransitionOp::create(
            fb, loc, StringRef(ec.target),
            [&]() {
              Value notCond = comb::createOrFoldNot(fb, loc, condArg);
              Value g = ec.guard ? ec.guard(fb, loc) : Value();
              fsm::ReturnOp::create(fb, loc,
                                    composeGuard(fb, loc, {notCond, g}));
            },
            []() {});
        fb.setInsertionPointToEnd(tb);
      }
    });
  }

  // --- FRAME_i cycle states (+ WAIT_i / embedded child levels) ---
  for (unsigned i = 0; i < numStateFrames; ++i) {
    bool isLast = (i + 1 == numStateFrames);
    unsigned L = info.frameLatencies[i];
    auto &waitIdx = info.frameWaitIdx[i];
    bool frameHasLaunch = !waitIdx.empty();
    // The frame's single INLINED child, if any (planInlineLevel
    // guarantees solo + last-cycle for inlined children).
    LevelPlan *inlineChild =
        frameHasLaunch && waitIdx.size() == 1 &&
                plan.children[(unsigned)waitIdx.front()]
            ? plan.children[(unsigned)waitIdx.front()].get()
            : nullptr;
    unsigned inlineJ = inlineChild ? (unsigned)waitIdx.front() : 0;

    SmallVector<SmallVector<unsigned>> startsPerCycle(L), livesPerCycle(L);
    for (int j : waitIdx) {
      unsigned o = info.launchStartOffsets[(unsigned)j];
      if (o < L)
        startsPerCycle[o].push_back((unsigned)j);
      for (unsigned c = o; c < L; ++c)
        livesPerCycle[c].push_back((unsigned)j);
    }
    SmallVector<unsigned> allLaunches;
    for (int j : waitIdx)
      allLaunches.push_back((unsigned)j);

    // Continuation after this frame: the next frame, or the loop-back
    // set for the last state-frame.
    auto afterFrame = [&]() -> ExitConts {
      if (!isLast)
        return {{frameName(i + 1, 0),
                 [st = curStall](OpBuilder &b, Location l) -> Value {
                   return comb::createOrFoldNot(b, l, st);
                 }}};
      return loopBackConts();
    };

    for (unsigned c = 0; c < L; ++c) {
      bool isLastCycle = (c + 1 == L);
      int cycleStall =
          c < sl.inCycleStall[i].size() ? sl.inCycleStall[i][c] : -1;
      curStall = cycleStall >= 0
                     ? ctx.machine.getArgument((unsigned)cycleStall)
                     : stallArg;
      bool iterAdv = isLast && isLastCycle && !frameHasLaunch;
      auto a = baseAssigns();
      a.push_back({sl.outFrameActiveBase + i, ctx.trueVal});
      if (iterAdv)
        a.push_back({sl.outIterAdvance, ctx.trueVal});
      for (unsigned j : startsPerCycle[c])
        a.push_back({sl.outChildStartBase + j, ctx.trueVal});
      for (unsigned j : livesPerCycle[c])
        a.push_back({sl.outChildActiveBase + j, ctx.trueVal});
      if (info.frameCycleOutBase[i] >= 0) {
        unsigned base = (unsigned)sl.outCycleBase +
                        (unsigned)info.frameCycleOutBase[i];
        a.push_back({base + c, ctx.trueVal});
      }
      if (inlineChild && isLastCycle)
        // The launcher cycle: the child's inits latch on this edge.
        a.push_back({inlineChild->slots.outFirstIter, ctx.trueVal});

      ctx.emitState(frameName(i, c), a, [&](Block *tb) {
        fb.setInsertionPointToEnd(tb);
        if (!isLastCycle) {
          fsm::TransitionOp::create(
              fb, loc, StringRef(frameName(i, c + 1)),
              [&]() { fsm::ReturnOp::create(fb, loc, notStallOf(fb, loc)); },
              []() {});
          return;
        }
        if (inlineChild) {
          // Enter the child's states directly (the launch hop is gone);
          // the child's exits continue with this frame's continuation.
          emitLevelEntry(ctx, *inlineChild, tb, notStallOf, afterFrame());
          return;
        }
        if (frameHasLaunch) {
          fsm::TransitionOp::create(
              fb, loc, StringRef(waitName(i)),
              [&]() { fsm::ReturnOp::create(fb, loc, notStallOf(fb, loc)); },
              []() {});
          return;
        }
        for (const ExitCont &ec : afterFrame()) {
          fsm::TransitionOp::create(
              fb, loc, StringRef(ec.target),
              [&]() {
                Value g = ec.guard ? ec.guard(fb, loc) : Value();
                fsm::ReturnOp::create(fb, loc,
                                      g ? g : Value(ctx.trueVal));
              },
              []() {});
          fb.setInsertionPointToEnd(tb);
        }
      });
    }
    // Past the frame's cycles (its WAIT, an inlined child's states), the
    // level's own stall.
    curStall = stallArg;

    if (inlineChild) {
      // The child's whole span drives this level's child_active slot (the
      // frame-merge gate that holds this frame's addresses through the
      // child), plus everything the parent span drives.
      SmallVector<unsigned> childSpan(spanSlots.begin(), spanSlots.end());
      childSpan.push_back(sl.outChildActiveBase + inlineJ);
      emitLevelStates(ctx, *inlineChild, childSpan, afterFrame());
      continue;
    }
    if (!frameHasLaunch)
      continue;

    // WAIT_i for pipeline / outlined children: exit on all dones.
    auto allDonesGuard = [&, allLaunches](OpBuilder &b,
                                          Location l) -> Value {
      Value g;
      for (unsigned j : allLaunches) {
        assert(sl.inChildDone[j] >= 0 && "inlined child kept a WAIT");
        Value d = ctx.machine.getArgument((unsigned)sl.inChildDone[j]);
        g = g ? comb::AndOp::create(b, l, g, d).getResult() : d;
      }
      return g;
    };
    {
      auto a = baseAssigns();
      for (unsigned j : allLaunches)
        a.push_back({sl.outChildActiveBase + j, ctx.trueVal});
      ctx.emitState(waitName(i), a, [&](Block *tb) {
        fb.setInsertionPointToEnd(tb);
        for (const ExitCont &ec : afterFrame()) {
          fsm::TransitionOp::create(
              fb, loc, StringRef(ec.target),
              [&]() {
                Value dones = allDonesGuard(fb, loc);
                Value g = ec.guard ? ec.guard(fb, loc) : Value();
                fsm::ReturnOp::create(fb, loc,
                                      composeGuard(fb, loc, {dones, g}));
              },
              []() {});
          fb.setInsertionPointToEnd(tb);
        }
      });
    }
  }

  // Registered issue arms for pre-armed launches (pipelines only).
  for (auto [j, pa] : llvm::enumerate(info.launchPreArm))
    if (pa)
      plan.slots.outIssueArm[j] = -2; // marked; appended after all states
}

fsm::MachineOp LoopScheduleToFSMPass::createUnifiedFSM(
    OpBuilder &builder, Location loc, StringRef fsmName,
    ArrayRef<int> frameChildKind, ArrayRef<unsigned> entryLatencies,
    ArrayRef<unsigned> entryGroup,
    MutableArrayRef<std::unique_ptr<LevelPlan>> entryPlans,
    ArrayRef<bool> preArmEntries, UnifiedFsmResult &out) {
  auto *ctx = builder.getContext();
  auto i1 = builder.getI1Type();
  unsigned numFrames = frameChildKind.size();

  unsigned numChildren = 0;
  SmallVector<int> childIndexForFrame(numFrames, -1);
  for (unsigned i = 0; i < numFrames; ++i)
    if (frameChildKind[i] >= 0)
      childIndexForFrame[i] = (int)numChildren++;

  struct Group {
    unsigned first;
    SmallVector<unsigned> members;
    bool hasChild = false;
    bool allStateless = true;
    int doneArg = -1;
    LevelPlan *inlinePlan = nullptr; // solo kind-0 member lowered inline
  };
  SmallVector<Group> groupList;
  for (unsigned i = 0; i < numFrames; ++i) {
    if (groupList.empty() ||
        entryGroup[i] != entryGroup[groupList.back().first])
      groupList.push_back({i, {}, false, true, -1, nullptr});
    Group &g = groupList.back();
    g.members.push_back(i);
    if (frameChildKind[i] >= 0)
      g.hasChild = true;
    if (frameChildKind[i] != -2)
      g.allStateless = false;
  }
  for (Group &g : groupList)
    if (g.members.size() == 1 && entryPlans[g.first])
      g.inlinePlan = entryPlans[g.first].get();

  // A group takes a done input when it waits on children the machine
  // does not itself contain.
  out.groupTakesDone.clear();
  unsigned numWaitGroups = 0;
  for (Group &g : groupList) {
    if (!g.hasChild)
      continue;
    bool takes = g.inlinePlan == nullptr;
    out.groupTakesDone.push_back(takes);
    if (takes)
      g.doneArg = 1 + (int)numWaitGroups++;
  }

  auto latencyOf = [&](unsigned i) -> unsigned {
    unsigned l = i < entryLatencies.size() ? entryLatencies[i] : 1;
    return frameChildKind[i] < 0 ? std::max(l, 1u) : 1u;
  };
  out.entryCycleOutBase.assign(numFrames, -1);
  unsigned totalCycleOuts = 0;
  for (unsigned i = 0; i < numFrames; ++i)
    if (latencyOf(i) > 1) {
      out.entryCycleOutBase[i] = (int)totalCycleOuts;
      totalCycleOuts += latencyOf(i);
    }

  // --- Layout ---
  SmallVector<Attribute> argNames, resNames;
  unsigned numInputs = 0, numOutputs = 0;
  argNames.push_back(builder.getStringAttr("start"));
  numInputs = 1 + numWaitGroups;
  for (unsigned i = 0; i < numWaitGroups; ++i)
    argNames.push_back(
        builder.getStringAttr("group_done_" + std::to_string(i)));
  resNames.push_back(builder.getStringAttr("done"));
  for (unsigned i = 0; i < numChildren; ++i)
    resNames.push_back(
        builder.getStringAttr("child_start_" + std::to_string(i)));
  for (unsigned i = 0; i < numFrames; ++i)
    resNames.push_back(
        builder.getStringAttr("frame_running_" + std::to_string(i)));
  numOutputs = 1 + numChildren + numFrames + totalCycleOuts;
  for (unsigned i = 0; i < numFrames; ++i)
    for (unsigned c = 0; out.entryCycleOutBase[i] >= 0 && c < latencyOf(i);
         ++c)
      resNames.push_back(builder.getStringAttr(
          "frame_cycle_" + std::to_string(i) + "_" + std::to_string(c)));
  for (auto &plan : entryPlans)
    if (plan)
      layoutLevel(*plan, builder, argNames, resNames, numInputs, numOutputs);
  out.numInputs = numInputs;
  out.numOutputs = numOutputs;

  SmallVector<Type> inputTypes(numInputs, i1), outputTypes(numOutputs, i1);
  auto funcType = FunctionType::get(ctx, inputTypes, outputTypes);
  auto machine =
      fsm::MachineOp::create(builder, loc, fsmName, "IDLE", funcType);
  machine.setArgNamesAttr(builder.getArrayAttr(argNames));
  machine.setResNamesAttr(builder.getArrayAttr(resNames));

  OpBuilder fb(ctx);
  fb.setInsertionPointToEnd(&machine.getBody().front());
  Value trueVal = hw::ConstantOp::create(fb, loc, i1, 1);
  Value falseVal = hw::ConstantOp::create(fb, loc, i1, 0);
  UnifiedFsmCtx uctx{fb, loc, machine, trueVal, falseVal, numOutputs};

  // Every level's first_iter variable exists before any state does: the
  // LAUNCHER state's entry transition updates it, and launchers are
  // emitted before their level's own states.
  std::function<void(LevelPlan &)> makeFiVars = [&](LevelPlan &plan) {
    plan.fiVar = fsm::VariableOp::create(fb, loc, i1, fb.getBoolAttr(true),
                                         plan.node->prefix + "_first_iter");
    for (auto &c : plan.children)
      if (c)
        makeFiVars(*c);
  };
  for (auto &plan : entryPlans)
    if (plan)
      makeFiVars(*plan);

  auto nextEmittedState = [&](unsigned g) -> std::string {
    for (unsigned j = g + 1; j < groupList.size(); ++j)
      if (!groupList[j].allStateless)
        return "FRAME_" + std::to_string(groupList[j].first);
    return "DONE";
  };
  int firstEmitted = -1;
  for (unsigned g = 0; g < groupList.size(); ++g)
    if (!groupList[g].allStateless) {
      firstEmitted = (int)groupList[g].first;
      break;
    }

  // --- IDLE ---
  // (See the reverted IDLE->WAIT bypass note in the git history: entry
  // stays a plain start-guarded arc into the first frame.)
  uctx.emitState("IDLE", {}, [&](Block *tb) {
    fb.setInsertionPointToEnd(tb);
    std::string entryTarget = firstEmitted < 0
                                  ? std::string("DONE")
                                  : "FRAME_" + std::to_string(firstEmitted);
    fsm::TransitionOp::create(
        fb, loc, StringRef(entryTarget),
        [&]() { fsm::ReturnOp::create(fb, loc, machine.getArgument(0)); },
        []() {});
  });

  // --- FRAME_g / WAIT_g (or embedded levels) per group ---
  for (unsigned g = 0; g < groupList.size(); ++g) {
    Group &grp = groupList[g];
    if (grp.allStateless)
      continue;
    std::string frameNameS = "FRAME_" + std::to_string(grp.first);
    std::string nextState = nextEmittedState(g);
    bool isLeaf = !grp.hasChild;

    SmallVector<std::pair<unsigned, Value>> groupAssignsBase;
    SmallVector<unsigned> groupRunningSlots;
    for (unsigned i : grp.members) {
      if (frameChildKind[i] >= 0)
        groupAssignsBase.push_back(
            {1u + (unsigned)childIndexForFrame[i], trueVal});
      if (frameChildKind[i] != -2)
        groupRunningSlots.push_back(1 + numChildren + i);
    }
    for (unsigned s : groupRunningSlots)
      groupAssignsBase.push_back({s, trueVal});

    unsigned lat = latencyOf(grp.first);
    for (unsigned c = 0; c < lat; ++c) {
      std::string stateName =
          c == 0 ? frameNameS : frameNameS + "_C" + std::to_string(c);
      std::string succ =
          (c + 1 < lat)
              ? frameNameS + "_C" + std::to_string(c + 1)
              : (isLeaf ? nextState : "WAIT_" + std::to_string(grp.first));
      SmallVector<std::pair<unsigned, Value>> a;
      for (auto &kv : groupAssignsBase) {
        // Leaf groups do not pulse child starts (there are none).
        a.push_back(kv);
      }
      if (out.entryCycleOutBase[grp.first] >= 0) {
        unsigned base = 1 + numChildren + numFrames +
                        (unsigned)out.entryCycleOutBase[grp.first];
        a.push_back({base + c, trueVal});
      }
      if (grp.inlinePlan && c + 1 == lat)
        a.push_back({grp.inlinePlan->slots.outFirstIter, trueVal});
      uctx.emitState(stateName, a, [&](Block *tb) {
        fb.setInsertionPointToEnd(tb);
        if (c + 1 == lat && grp.inlinePlan) {
          emitLevelEntry(uctx, *grp.inlinePlan, tb, nullptr,
                         {{nextState, nullptr}});
          return;
        }
        fsm::TransitionOp::create(fb, loc, StringRef(succ));
      });
    }

    if (grp.inlinePlan) {
      SmallVector<unsigned> span(groupRunningSlots.begin(),
                                 groupRunningSlots.end());
      emitLevelStates(uctx, *grp.inlinePlan, span,
                      {{nextState, nullptr}});
      continue;
    }
    if (!isLeaf) {
      std::string waitNameS = "WAIT_" + std::to_string(grp.first);
      SmallVector<std::pair<unsigned, Value>> a;
      for (unsigned s : groupRunningSlots)
        a.push_back({s, trueVal});
      unsigned doneArgIdx = (unsigned)grp.doneArg;
      uctx.emitState(waitNameS, a, [&](Block *tb) {
        fb.setInsertionPointToEnd(tb);
        fsm::TransitionOp::create(
            fb, loc, StringRef(nextState),
            [&]() {
              fsm::ReturnOp::create(fb, loc,
                                    machine.getArgument(doneArgIdx));
            },
            []() {});
      });
    }
  }

  // --- DONE ---
  uctx.emitState("DONE", {{0u, trueVal}}, [&](Block *tb) {
    fb.setInsertionPointToEnd(tb);
    // No start arc: ready clears on the registered Moore done, so the
    // next start lands in IDLE (historical protocol timing; keeps the
    // child-done chain out of tx_in_flight's cone).
    fsm::TransitionOp::create(fb, loc, StringRef("IDLE"));
  });

  // --- Registered issue arms ---
  // Function entries first (entry order), then every level's pre-armed
  // launches (pre-order) — each appends one machine output.
  out.entryIssueArmIdx.assign(numFrames, -1);
  unsigned armOut = numOutputs;
  for (auto [ei, pa] : llvm::enumerate(preArmEntries))
    if (pa) {
      addRegisteredLaunchArm(machine, "FRAME_" + std::to_string(ei),
                             "issue_arm_" + std::to_string(ei));
      out.entryIssueArmIdx[ei] = (int)armOut++;
    }
  std::function<void(LevelPlan &)> armLevel = [&](LevelPlan &plan) {
    for (auto [j, pa] : llvm::enumerate(plan.info.launchPreArm))
      if (pa) {
        addRegisteredLaunchArm(
            machine,
            levelFrameStateName(plan.node->prefix,
                                plan.info.frameLatencies,
                                plan.info.waitFrameIndices[j],
                                plan.info.launchStartOffsets[j]),
            (plan.node->prefix + "_issue_arm_" + Twine(j)).str());
        plan.slots.outIssueArm[j] = (int)armOut++;
      }
    for (auto &child : plan.children)
      if (child)
        armLevel(*child);
  };
  for (auto &plan : entryPlans)
    if (plan)
      armLevel(*plan);

  return machine;
}

//===----------------------------------------------------------------------===//
// Loop module creation helpers
//===----------------------------------------------------------------------===//

/// Create an hw.module for a single sequential loop.
static hw::HWModuleOp createLoopModule(
    OpBuilder &builder, Location loc, StringRef moduleName,
    ArrayRef<Value> capturedValues,
    ArrayRef<PortArgInfo> memrefArgs,
    ArrayRef<Type> resultTypes,
    IRMapping &capturedMapping,
    DenseMap<Value, MemPortMapping> &localMemPortMap,
    unsigned &clkIdx, unsigned &rstIdx, unsigned &startIdx) {

  auto *ctx = builder.getContext();
  SmallVector<hw::PortInfo> ports;
  unsigned inputIdx = 0;

  auto clockType = seq::ClockType::get(ctx);
  ports.push_back({{builder.getStringAttr("clk"), clockType,
                     hw::ModulePort::Direction::Input}});
  clkIdx = inputIdx++;

  ports.push_back({{builder.getStringAttr("rst"), builder.getI1Type(),
                     hw::ModulePort::Direction::Input}});
  rstIdx = inputIdx++;

  ports.push_back({{builder.getStringAttr("start"), builder.getI1Type(),
                     hw::ModulePort::Direction::Input}});
  startIdx = inputIdx++;

  for (auto [i, val] : llvm::enumerate(capturedValues)) {
    ports.push_back({{builder.getStringAttr("cap_" + std::to_string(i)),
                       val.getType(), hw::ModulePort::Direction::Input}});
    inputIdx++;
  }

  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    bool hasRdInput = memInfo.isAmcPort ? memInfo.isRead : true;
    if (!hasRdInput)
      continue;
    std::string baseName = "mem" + std::to_string(i);
    bool multi = memInfo.numPorts > 1;
    for (unsigned port = 0; port < memInfo.numPorts; ++port) {
      std::string portPrefix = multi ? (baseName + "_p" +
                                         std::to_string(port))
                                     : baseName;
      ports.push_back({{builder.getStringAttr(portPrefix + "_rd_data"),
                         memInfo.elementType,
                         hw::ModulePort::Direction::Input}});
      inputIdx++;
    }
  }
  // For amc-port memrefs, also plumb the per-port `done` signal in.
  // The memory module emits an honest 1-cycle pulse on the cycle the
  // arbiter actually services this consumer; the loop FSM uses it to
  // freeze the pipeline (and capture the live rdData) until every
  // consumer of a shared multi-output arbiter has been served. Memref-
  // backed entries (function-arg memrefs / local hlmems) don't expose
  // a done signal — those reads complete in fixed latency and don't
  // need a handshake.
  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    if (!memInfo.isAmcPort || !memInfo.hasDone)
      continue;
    std::string baseName = "mem" + std::to_string(i);
    ports.push_back({{builder.getStringAttr(baseName + "_done"),
                       builder.getI1Type(),
                       hw::ModulePort::Direction::Input}});
    inputIdx++;
  }
  // Split write-completion for rw dyn faces; plumbed like `done`.
  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    if (!memInfo.isAmcPort || !memInfo.hasWrDone)
      continue;
    std::string baseName = "mem" + std::to_string(i);
    ports.push_back({{builder.getStringAttr(baseName + "_wr_done"),
                       builder.getI1Type(),
                       hw::ModulePort::Direction::Input}});
    inputIdx++;
  }
  // Same-cycle acceptance level for dynamic ports (issue backpressure for
  // posted accesses); plumbed like `done` above.
  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    if (!memInfo.isAmcPort || !memInfo.hasReady)
      continue;
    std::string baseName = "mem" + std::to_string(i);
    ports.push_back({{builder.getStringAttr(baseName + "_ready"),
                       builder.getI1Type(),
                       hw::ModulePort::Direction::Input}});
    inputIdx++;
  }
  // Write-/read-drain levels for posted AXI faces (RAW/WAR fence); plumbed
  // like `ready` above. rd_idle first, then wr_idle.
  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    if (!memInfo.isAmcPort || !memInfo.hasRdIdle)
      continue;
    std::string baseName = "mem" + std::to_string(i);
    ports.push_back({{builder.getStringAttr(baseName + "_rd_idle"),
                       builder.getI1Type(),
                       hw::ModulePort::Direction::Input}});
    inputIdx++;
  }
  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    if (!memInfo.isAmcPort || !memInfo.hasWrIdle)
      continue;
    std::string baseName = "mem" + std::to_string(i);
    ports.push_back({{builder.getStringAttr(baseName + "_wr_idle"),
                       builder.getI1Type(),
                       hw::ModulePort::Direction::Input}});
    inputIdx++;
  }

  ports.push_back({{builder.getStringAttr("done"), builder.getI1Type(),
                     hw::ModulePort::Direction::Output}});

  for (auto [i, ty] : llvm::enumerate(resultTypes)) {
    ports.push_back({{builder.getStringAttr("result_" + std::to_string(i)), ty,
                       hw::ModulePort::Direction::Output}});
  }

  for (auto [i, memInfo] : llvm::enumerate(memrefArgs))
    appendPortOutputPorts(builder, "mem" + std::to_string(i), memInfo, ports);

  hw::ModulePortInfo portInfo(ports);
  auto hwMod = hw::HWModuleOp::create(builder, loc,
                                        builder.getStringAttr(moduleName),
                                        portInfo, ArrayAttr{}, {},
                                        StringAttr{}, false);

  Block *hwBody = hwMod.getBodyBlock();
  unsigned argIdx = 3; // skip clk, rst, start

  for (auto [i, val] : llvm::enumerate(capturedValues)) {
    capturedMapping.map(val, hwBody->getArgument(argIdx++));
  }

  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    MemPortMapping mp;
    bool hasRdInput = memInfo.isAmcPort ? memInfo.isRead : true;
    if (hasRdInput) {
      mp.rdData = hwBody->getArgument(argIdx++);
      for (unsigned k = 1; k < memInfo.numPorts; ++k) {
        PortDrives p;
        p.rdData = hwBody->getArgument(argIdx++);
        p.addrs.assign(memInfo.addrWidths.size(), Value());
        mp.extraPorts.push_back(p);
      }
    }
    mp.addrs.assign(memInfo.addrWidths.size(), Value());
    localMemPortMap[memInfo.originalArg] = mp;
  }
  // Mirror the order of the `mem*_done` input ports added above.
  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    if (!memInfo.isAmcPort || !memInfo.hasDone)
      continue;
    localMemPortMap[memInfo.originalArg].done = hwBody->getArgument(argIdx++);
  }
  // Mirror the order of the `mem*_wr_done` input ports added above.
  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    if (!memInfo.isAmcPort || !memInfo.hasWrDone)
      continue;
    localMemPortMap[memInfo.originalArg].wrDone =
        hwBody->getArgument(argIdx++);
  }
  // Mirror the order of the `mem*_ready` input ports added above.
  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    if (!memInfo.isAmcPort || !memInfo.hasReady)
      continue;
    localMemPortMap[memInfo.originalArg].ready = hwBody->getArgument(argIdx++);
  }
  // Mirror the order of the `mem*_rd_idle` / `mem*_wr_idle` input ports.
  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    if (!memInfo.isAmcPort || !memInfo.hasRdIdle)
      continue;
    localMemPortMap[memInfo.originalArg].rdIdle = hwBody->getArgument(argIdx++);
  }
  for (auto [i, memInfo] : llvm::enumerate(memrefArgs)) {
    if (!memInfo.isAmcPort || !memInfo.hasWrIdle)
      continue;
    localMemPortMap[memInfo.originalArg].wrIdle = hwBody->getArgument(argIdx++);
  }

  return hwMod;
}

/// Build hw.output for a loop module.
static void buildLoopModuleOutput(
    OpBuilder &builder, Location loc,
    DenseMap<Value, MemPortMapping> &localMemPortMap,
    ArrayRef<PortArgInfo> memrefArgs,
    Value doneSignal,
    ArrayRef<Value> resultValues) {

  SmallVector<Value> outputs;

  outputs.push_back(doneSignal);

  for (Value v : resultValues)
    outputs.push_back(v);

  for (auto &memInfo : memrefArgs)
    appendPortOutputValues(builder, loc, memInfo, memInfo.originalArg,
                           localMemPortMap, outputs);

  hw::OutputOp::create(builder, loc, outputs);
}

/// Merge per-step memory port mappings into a single mapping using
/// step_running signals. Loops over each declared port of the memref
/// independently — accesses bound to port K only contend with other
/// port-K accesses.
///
/// `stepGroups` (optional) declares which steps can run CONCURRENTLY:
/// sibling launches of one function frame share a group id and their
/// gates are high simultaneously. For such steps a pure gate-keyed
/// priority mux would let the first active step's idle (zero) drives
/// shadow another concurrent step's real access to a port it doesn't
/// even use, so their addr/wrData select on the step's ACTUAL enables
/// instead (amc ports announce every access through wr_en/rd_en; a step
/// with no access contributes 0 and never wins). Steps in distinct
/// groups — or all steps, when `stepGroups` is empty (the sequential
/// loop path) — are mutually exclusive and keep the exact historical
/// raw-gate selection. Enables always merge as OR of gate-qualified
/// terms, which is equivalent to the historical mux under exclusive
/// gates and correct under concurrency.
static void
mergeStepMemPorts(OpBuilder &builder, Location loc, Value clk, Value rst,
                  ArrayRef<DenseMap<Value, MemPortMapping>> perStepPorts,
                  ArrayRef<Value> stepRunningSignals,
                  ArrayRef<PortArgInfo> memrefArgs,
                  DenseMap<Value, MemPortMapping> &mergedPorts,
                  ArrayRef<unsigned> stepGroups = {}) {

  auto i1 = builder.getI1Type();

  for (auto &memInfo : memrefArgs) {
    auto &merged = mergedPorts[memInfo.originalArg];

    for (unsigned port = 0; port < memInfo.numPorts; ++port) {
      // Addresses and data no step drives stay null (see selectPortDrive).
      SmallVector<Value> addrs(memInfo.addrWidths.size());
      Value wrData;
      Value wrEn = hw::ConstantOp::create(builder, loc, i1, 0);
      Value rdEn = memInfo.requiresRdEn
                       ? hw::ConstantOp::create(builder, loc, i1, 0)
                       : Value();
      // The steps so far that access the port, for the one-accessor check.
      Value accessed;

      for (int i = perStepPorts.size() - 1; i >= 0; --i) {
        auto it = perStepPorts[i].find(memInfo.originalArg);
        if (it == perStepPorts[i].end())
          continue;
        PortDrivesView pv = portView(it->second, port);
        Value gate = stepRunningSignals[i];
        // Gate-qualified enables for this step.
        Value stepWrEn = pv.wrEn ? pv.wrEn
            : hw::ConstantOp::create(builder, loc, i1, 0);
        Value gatedWrEn = comb::AndOp::create(builder, loc, gate, stepWrEn);
        Value gatedRdEn;
        if (memInfo.requiresRdEn) {
          Value stepRdEn = pv.rdEn ? pv.rdEn
              : hw::ConstantOp::create(builder, loc, i1, 0);
          gatedRdEn = comb::AndOp::create(builder, loc, gate, stepRdEn);
        }
        // Address/data selector: the step's live access. Amc ports always
        // announce an access through an enable (wr_en for stores, rd_en
        // for loads — a write-only port's wr_en IS its only enable), so a
        // concurrent step that never touches the port contributes 0 and
        // never wins. Plain memref ports read passively (no rd_en), so
        // they keep the historical raw-gate selection.
        // Address/data selector. Steps whose gates are mutually
        // exclusive (different concurrency groups — the historical
        // sequential chain) keep the raw gate: it is exact and imposes
        // no requirements on how the step models its enables. Steps that
        // can run CONCURRENTLY (same group: sibling launches of one
        // frame) qualify with their actual enables, so a concurrent step
        // that never touches this port (rd_en = wr_en = 0) cannot shadow
        // the owning step's address. Amc ports always announce accesses
        // through an enable (wr_en for stores, rd_en for loads); plain
        // memref ports read passively, but local memrefs are never
        // shared across concurrent siblings (the binder gives concurrent
        // accesses distinct ports), so the enable term only ever
        // tightens amc-port selection.
        bool concurrentStep =
            !stepGroups.empty() &&
            llvm::count(stepGroups, stepGroups[i]) > 1;
        Value sel = gate;
        if (concurrentStep && memInfo.isAmcPort) {
          sel = gatedWrEn;
          if (gatedRdEn)
            sel = comb::OrOp::create(builder, loc, sel, gatedRdEn);
        }
        if (Value stepEn = anyEnable(builder, loc, pv.rdEn, pv.wrEn)) {
          stepEn = comb::AndOp::create(builder, loc, gate, stepEn, false);
          assertOneAccessor(builder, loc, clk, rst, stepEn, accessed);
          accessed = accessed ? (Value)comb::OrOp::create(
                                    builder, loc, accessed, stepEn, false)
                              : stepEn;
        }
        for (auto [d, w] : llvm::enumerate(memInfo.addrWidths)) {
          Value stepAddr =
              (pv.addrs && d < pv.addrs->size()) ? (*pv.addrs)[d] : Value();
          addrs[d] = selectPortDrive(builder, loc, sel, stepAddr, addrs[d]);
        }
        wrData = selectPortDrive(builder, loc, sel, pv.wrData, wrData);
        wrEn = comb::OrOp::create(builder, loc, gatedWrEn, wrEn);
        if (memInfo.requiresRdEn)
          rdEn = comb::OrOp::create(builder, loc, gatedRdEn, rdEn);
      }

      PortDrivesRef mref = portRef(merged, port);
      *mref.addrs = std::move(addrs);
      *mref.wrData = wrData;
      *mref.wrEn = wrEn;
      if (memInfo.requiresRdEn)
        *mref.rdEn = rdEn;
    }
  }
}

/// Merge per-pipeline-stage memory port mappings into a single mapping using
/// per-stage clock-enable signals. When the pipeline's II is at least the
/// stage count, each `stageCE[i]` pulses in a distinct cycle within the II
/// window, so the selectors are mutually exclusive and a priority mux suffices.
/// `outPorts` keeps the caller-provided `rdData` unchanged and only overwrites
/// the addrs/wrData/wrEn fields with the muxed values.
static void
muxStageMemPorts(OpBuilder &builder, Location loc, Value clk, Value rst,
                 ArrayRef<DenseMap<Value, MemPortMapping>> perStagePorts,
                 ArrayRef<Value> stageCE,
                 DenseMap<Value, MemPortMapping> &outPorts) {

  auto i1 = builder.getI1Type();

  // Collect every memref that is accessed by any stage.
  SmallVector<Value, 4> memrefs;
  llvm::SmallDenseSet<Value> seen;
  for (auto &stagePorts : perStagePorts) {
    for (auto &entry : stagePorts) {
      if (seen.insert(entry.first).second)
        memrefs.push_back(entry.first);
    }
  }

  for (Value memref : memrefs) {
    // Derive per-dim addr widths and read-enable need from the stage ports
    // themselves rather than the memref type — the latter does not exist
    // for amc port-typed values.
    SmallVector<unsigned> widths;
    bool needsRdEn = false;
    for (auto &stagePorts : perStagePorts) {
      auto it = stagePorts.find(memref);
      if (it == stagePorts.end())
        continue;
      const MemPortMapping &ports = it->second;
      if (widths.empty() && !ports.addrs.empty()) {
        for (Value a : ports.addrs)
          if (a)
            widths.push_back(cast<IntegerType>(a.getType()).getWidth());
      }
      if (ports.rdEn)
        needsRdEn = true;
    }
    // Zero-address ports are real: stream beat faces (burst_pop/burst_push)
    // drive rdEn/wrData/wrEn with no address slots. Only skip a memref with
    // no consumer-side drives at all.
    bool anyDrive = needsRdEn;
    for (auto &stagePorts : perStagePorts) {
      auto it = stagePorts.find(memref);
      if (it == stagePorts.end())
        continue;
      const MemPortMapping &ports = it->second;
      if (ports.wrEn || ports.wrData ||
          llvm::any_of(ports.addrs, [](Value v) { return (bool)v; }))
        anyDrive = true;
    }
    if (!anyDrive)
      continue; // nothing to mux for this memref (probably read-only with
                // data-type already known to caller — not our concern).

    // Use the caller's pre-existing contributions (if any) as the
    // fallback values — so static at-body ops that set addr/wrEn at
    // non-pipeline cycles continue to drive those signals when no
    // stage is active. Without this, a load at at-K inside a wait
    // frame has its address wiped the moment the pipeline runs
    // muxStageMemPorts on the same memref.
    auto &existing = outPorts[memref];
    // Addresses and data nothing drives stay null (see selectPortDrive).
    SmallVector<Value> addrs(widths.size());
    for (unsigned d = 0; d < widths.size() && d < existing.addrs.size(); ++d)
      addrs[d] = existing.addrs[d];
    Value wrData = existing.wrData;
    Value wrEn = existing.wrEn
                      ? existing.wrEn
                      : hw::ConstantOp::create(builder, loc, i1, 0);
    Value rdEn;
    if (needsRdEn)
      rdEn = existing.rdEn ? existing.rdEn
                           : hw::ConstantOp::create(builder, loc, i1, 0);
    // What accesses the port so far, for the one-accessor check.
    Value accessed = anyEnable(builder, loc, existing.rdEn, existing.wrEn);

    // Priority mux chain — last stage has lowest priority. Stages that did
    // not actually touch this memref (no address, no write) contribute
    // nothing: folding in their zero-address would clobber a concurrent
    // stage's real address, since in the pipelined steady state every
    // stageCE is high simultaneously.
    for (int s = (int)perStagePorts.size() - 1; s >= 0; --s) {
      auto it = perStagePorts[s].find(memref);
      if (it == perStagePorts[s].end())
        continue;
      const MemPortMapping &ports = it->second;
      bool hasAddr = llvm::any_of(ports.addrs,
                                  [](Value v) { return (bool)v; });
      if (!hasAddr && !ports.wrData && !ports.wrEn && !ports.rdEn)
        continue;
      Value gate = stageCE[s];
      if (Value stageEn = anyEnable(builder, loc, ports.rdEn, ports.wrEn)) {
        assertOneAccessor(builder, loc, clk, rst, stageEn, accessed);
        accessed = accessed ? (Value)comb::OrOp::create(builder, loc, accessed,
                                                        stageEn, false)
                            : stageEn;
      }
      for (unsigned d = 0; d < widths.size(); ++d) {
        Value stageAddr = d < ports.addrs.size() ? ports.addrs[d] : Value();
        addrs[d] = selectPortDrive(builder, loc, gate, stageAddr, addrs[d]);
      }
      wrData = selectPortDrive(builder, loc, gate, ports.wrData, wrData);
      if (ports.wrEn)
        wrEn = comb::MuxOp::create(builder, loc, gate, ports.wrEn, wrEn);
      if (needsRdEn && ports.rdEn)
        rdEn = comb::MuxOp::create(builder, loc, gate, ports.rdEn, rdEn);
    }

    auto &out = outPorts[memref];
    out.addrs = std::move(addrs);
    out.wrData = wrData;
    out.wrEn = wrEn;
    if (needsRdEn)
      out.rdEn = rdEn;
    // rdData is preserved (it is set by the caller from the module's input
    // port and shared across all stages).
  }
}

//===----------------------------------------------------------------------===//
// Modular loop lowering (one hw.module per sequential loop)
//===----------------------------------------------------------------------===//

/// Minimum at-offset at which pipeline iter_arg `argIdx` is read inside
/// `pipOp` (users outside any `loopschedule.at` count as offset 0), or
/// UINT_MAX when the argument is never read. Shared between the early
/// child_start peephole's init-timing guard and the iter-arg preload
/// depth in `lowerPipelineChild` — the two MUST agree: the peephole only
/// guarantees a same-frame-produced init is readable by cycle
/// `start + firstUse`, and the preload samples the init at exactly that
/// cycle. (This lowering assumes stage at-offsets are contiguous from 0,
/// i.e. offset == position in the stage list — the same invariant the
/// stageCE indexing relies on elsewhere.)
static unsigned firstIterArgUseOffset(loopschedule::LoopSchedulePipelineOp pipOp,
                                      unsigned argIdx) {
  BlockArgument arg = pipOp.getStagesBlock().getArgument(argIdx);
  unsigned firstUse = UINT_MAX;
  for (auto *user : arg.getUsers()) {
    LoopScheduleAtOp userAt;
    Operation *anc = user;
    while (anc && anc != pipOp.getOperation()) {
      if ((userAt = dyn_cast<LoopScheduleAtOp>(anc)))
        break;
      anc = anc->getParentOp();
    }
    firstUse =
        std::min(firstUse, userAt ? (unsigned)userAt.getOffset() : 0u);
  }
  return firstUse;
}

/// The stages that read iter-arg `argIdx`; stage 0 for a use outside of any. Its
/// own update is no reader.
static SmallVector<unsigned>
iterArgReadStages(loopschedule::LoopSchedulePipelineOp pipOp, unsigned argIdx) {
  SmallVector<unsigned> stages;
  for (OpOperand &use : pipOp.getStagesBlock().getArgument(argIdx).getUses()) {
    auto update = dyn_cast<LoopScheduleIterArgUpdateOp>(use.getOwner());
    if (update && &use == &update.getIterArgMutable())
      continue;
    auto at = use.getOwner()->getParentOfType<LoopScheduleAtOp>();
    stages.push_back(at && pipOp->isAncestor(at) ? at.getOffset() : 0);
  }
  return stages;
}

/// Whether a static read of a pipeline shares its memory with another one there,
/// which may ask at the same port, or at one that has turns at the same RAM's.
static bool sharesMemory(Operation *read, LoopSchedulePipelineOp pipOp) {
  auto memoryOf = [](Operation *op) -> std::pair<Value, Operation *> {
    auto load = dyn_cast<HWLoadLoweringInterface>(op);
    if (!load || isSeqDynAccess(op))
      return {};
    return {load.getMemoryValue(), load.getMemoryValue().getDefiningOp()};
  };
  auto [port, memory] = memoryOf(read);
  return pipOp
      .walk([&, port = port, memory = memory](Operation *op) {
        auto [otherPort, other] = memoryOf(op);
        return op != read && otherPort &&
                       (otherPort == port || (memory && other == memory))
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}

/// The latency of the operator instances an `at` result is computed from
/// (the deepest, through comb ops of the same `at`), or none when it comes
/// from no instance: such a result is only valid that many cycles after the
/// `at`, from the instance's output, and its launch-consumer capture latches
/// it then.
static std::optional<unsigned>
atResultInstanceLatency(Value atResult,
                        analysis::OperatorLibraryAnalysis *operatorLibrary) {
  auto at = cast<loopschedule::LoopScheduleAtOp>(atResult.getDefiningOp());
  std::optional<unsigned> latency;
  SmallVector<Value> stack{
      at.getYieldOp().getOperand(cast<OpResult>(atResult).getResultNumber())};
  DenseSet<Value> seen;
  while (!stack.empty()) {
    Value v = stack.pop_back_val();
    Operation *def = v.getDefiningOp();
    if (!seen.insert(v).second || !def || !at->isAncestor(def) ||
        isa<LoadInterface, StoreInterface, LoopScheduleLoadOp,
            LoopScheduleStoreOp>(def))
      continue;
    unsigned opLatency = computeOpCycleLatency(def, operatorLibrary);
    if (def->hasAttr("loopschedule.operator") &&
        (opLatency > 0 || def->hasAttr("loopschedule.binding"))) {
      latency = std::max(latency.value_or(0), opLatency);
      continue;
    }
    // An `if`'s result is what its body yields.
    if (auto ifOp = dyn_cast<LoopScheduleIfOp>(def))
      if (Value yielded = ifYielded(ifOp, cast<OpResult>(v).getResultNumber()))
        stack.push_back(yielded);
    stack.append(def->operand_begin(), def->operand_end());
  }
  return latency;
}

/// Whether at result `atResult`, yielded in its at's cycle O, is computed
/// from an earlier at's operator result read in the cycle it becomes ready
/// (issue + latency = O): read there from the instance's output, which
/// holds it only in that cycle (a shared instance takes the next user's
/// operands, a pipelined one moves on). The value is the op's only in cycle
/// O, and a reader in a later one takes a capture made then. nussinov's
/// max, `max(x, a + b)` on a 1-cycle add, was read a cycle late from the
/// add's output, which held it only because the add was its shared
/// instance's first user, whose operands stand while no other's issues.
static bool
readsInstanceResultAtReady(Value atResult,
                           analysis::OperatorLibraryAnalysis *operatorLibrary) {
  auto at = cast<loopschedule::LoopScheduleAtOp>(atResult.getDefiningOp());
  unsigned offset = at.getOffset();
  SmallVector<Value> stack{
      at.getYieldOp().getOperand(cast<OpResult>(atResult).getResultNumber())};
  DenseSet<Value> seen;
  while (!stack.empty()) {
    Value v = stack.pop_back_val();
    Operation *def = v.getDefiningOp();
    if (!seen.insert(v).second || !def)
      continue;
    if (auto src = dyn_cast<loopschedule::LoopScheduleAtOp>(def)) {
      if (src != at && src->getBlock() == at->getBlock())
        if (std::optional<unsigned> latency =
                atResultInstanceLatency(v, operatorLibrary))
          if ((unsigned)src.getOffset() + *latency == offset)
            return true;
      continue;
    }
    if (!at->isAncestor(def) ||
        isa<LoadInterface, StoreInterface, LoopScheduleLoadOp,
            LoopScheduleStoreOp>(def))
      continue;
    // An operator instance in this at: its own latency governs the value
    // (atResultInstanceLatency).
    if (def->hasAttr("loopschedule.operator") &&
        (computeOpCycleLatency(def, operatorLibrary) > 0 ||
         def->hasAttr("loopschedule.binding")))
      continue;
    if (auto ifOp = dyn_cast<LoopScheduleIfOp>(def))
      if (Value yielded = ifYielded(ifOp, cast<OpResult>(v).getResultNumber()))
        stack.push_back(yielded);
    stack.append(def->operand_begin(), def->operand_end());
  }
  return false;
}

/// Residual in-at latency of at result `resIdx`: how many cycles past the
/// at's own offset O the value still needs before a capture register may
/// latch it. 1 — the historical floor (capture enable at O+1, readable
/// O+2) — unless the result is PURE COMB over (a) values stable before the
/// frame started and (b) at least one earlier-at STATIC load result whose
/// rd_data is combinationally live during cycle O (the load-indirection
/// shape: `extsi(rowptr load)` at O = loadAt + 1). Then the cone settles
/// within cycle O itself and the capture may latch at the END of O
/// (enable = gate[O], readable O+1) — one cycle earlier.
///
/// The predicate is deliberately narrow: a load issued in THIS at, a
/// multi-cycle operator anywhere in the cone, an earlier-at leaf that is
/// not a static load, or a leaf whose data-valid cycle is not O all keep
/// the floor at 1, so every capture outside the indirection shape — and
/// with it every other kernel's RTL — keeps its exact historical timing.
static unsigned
atResultResidualLatency(loopschedule::LoopScheduleAtOp atOp, unsigned resIdx,
                        analysis::OperatorLibraryAnalysis *operatorLibrary) {
  auto yield =
      cast<loopschedule::LoopScheduleYieldOp>(atOp.getBodyBlock().getTerminator());
  if (resIdx >= yield.getNumOperands())
    return 1;
  bool sawLiveLoadLeaf = false;
  SmallVector<Value> stack{yield.getOperand(resIdx)};
  DenseSet<Value> seen;
  while (!stack.empty()) {
    Value v = stack.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    Operation *def = v.getDefiningOp();
    if (!def)
      continue; // block argument: stable before the frame's cycles
    if (!atOp->isAncestor(def)) {
      // Leaf outside this at. An earlier at's result must be a static
      // load whose rd_data is live during OUR cycle; anything defined
      // before the frame is stable and imposes nothing.
      auto srcAt = dyn_cast<loopschedule::LoopScheduleAtOp>(def);
      if (!srcAt)
        continue; // pre-frame value (frames contain only at ops)
      if (srcAt->getParentOp() != atOp->getParentOp() ||
          srcAt.getOffset() >= atOp.getOffset())
        return 1;
      auto srcYield = cast<loopschedule::LoopScheduleYieldOp>(
          srcAt.getBodyBlock().getTerminator());
      unsigned srcIdx = cast<OpResult>(v).getResultNumber();
      if (srcIdx >= srcYield.getNumOperands())
        return 1;
      Operation *producer = srcYield.getOperand(srcIdx).getDefiningOp();
      auto load =
          producer ? dyn_cast<loopschedule::LoadInterface>(producer)
                   : loopschedule::LoadInterface();
      if (!load || load.isDynamic() ||
          (unsigned)srcAt.getOffset() + slowReadLatency(producer).value_or(1) !=
              (unsigned)atOp.getOffset())
        return 1;
      sawLiveLoadLeaf = true;
      continue;
    }
    // In-at cone op: must be a pure zero-latency combinational function.
    if (isa<loopschedule::LoopScheduleLaunchOp, loopschedule::LoadInterface,
            loopschedule::StoreInterface, loopschedule::LoopScheduleLoadOp,
            loopschedule::LoopScheduleStoreOp>(def) ||
        !isMemoryEffectFree(def) ||
        computeOpCycleLatency(def, operatorLibrary) != 0)
      return 1;
    for (Value operand : def->getOperands())
      stack.push_back(operand);
  }
  return sawLiveLoadLeaf ? 0 : 1;
}

/// Whether `yielded`, a value `atOp` yields, is computed in the at's cycle
/// by logic of its own: an op of nonzero delay in its cone within the at
/// (not wiring: a constant, a cast, a bitcast), over values valid during
/// the cycle. The scheduler starts a later cycle's consumer of it from a
/// register, and so must the lowering: read live, the two cycles' logic
/// chain into one path, which static timing takes for one cycle (nussinov:
/// `seq[i] + seq[j] == 3` in one cycle, the select and a shared add on it
/// in the next, 4 ns into a 3.33 ns clock). A cone with a load or a store
/// issued in the at, an operator instance, a launch or a dynamic access is
/// not: those values keep their own capture rules.
static bool
computedInAt(Value yielded, loopschedule::LoopScheduleAtOp atOp,
             analysis::OperatorLibraryAnalysis *operatorLibrary) {
  bool logic = false;
  SmallVector<Value> stack{yielded};
  DenseSet<Value> seen;
  while (!stack.empty()) {
    Value v = stack.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    Operation *def = v.getDefiningOp();
    if (!def || !atOp->isAncestor(def))
      continue; // valid during the cycle: a register, or an earlier at's
    if (auto ifOp = dyn_cast<loopschedule::LoopScheduleIfOp>(def)) {
      if (Value y = ifYielded(ifOp, cast<OpResult>(v).getResultNumber()))
        stack.push_back(y);
      stack.push_back(ifOp.getCond());
      continue;
    }
    if (isa<loopschedule::LoopScheduleLaunchOp, loopschedule::LoadInterface,
            loopschedule::StoreInterface, loopschedule::LoopScheduleLoadOp,
            loopschedule::LoopScheduleStoreOp>(def) ||
        !isMemoryEffectFree(def) || def->hasAttr("loopschedule.binding") ||
        computeOpCycleLatency(def, operatorLibrary) != 0)
      return false;
    if (!isa<arith::ConstantOp, hw::ConstantOp, arith::IndexCastOp,
             arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
             arith::BitcastOp>(def))
      logic = true;
    stack.append(def->operand_begin(), def->operand_end());
  }
  return logic;
}

/// Whether a sequential loop that `frame` launches reads `value` as it is
/// entered: as an init, or in the condition of its first iteration.
static bool readOnEntry(loopschedule::LoopScheduleFrameOp frame, Value value) {
  bool found = false;
  frame.walk([&](loopschedule::LoopScheduleSequentialOp loop) {
    if (loop->getParentOfType<loopschedule::LoopScheduleFrameOp>() != frame)
      return;
    found |= llvm::is_contained(loop->getOperands(), value);
    auto terminator = cast<loopschedule::LoopScheduleTerminatorOp>(
        loop.getScheduleBlock().getTerminator());
    SmallVector<Value> stack{terminator.getCondition()};
    DenseSet<Value> seen;
    while (!stack.empty() && !found) {
      Value v = stack.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      found |= v == value;
      Operation *def = v.getDefiningOp();
      if (!def || !loop->isAncestor(def))
        continue;
      unsigned i = cast<OpResult>(v).getResultNumber();
      if (auto at = dyn_cast<loopschedule::LoopScheduleAtOp>(def))
        stack.push_back(at.getYieldOp().getOperand(i));
      else if (auto inner = dyn_cast<loopschedule::LoopScheduleFrameOp>(def))
        stack.push_back(cast<loopschedule::LoopScheduleYieldOp>(
                            inner.getBodyBlock().getTerminator())
                            .getOperand(i));
      else
        stack.append(def->operand_begin(), def->operand_end());
    }
  });
  return found;
}

/// Whether at result `atResult` is held from its own cycle as a value its
/// at computes by logic (computedInAt), unless the loop's condition is
/// computed from it: the machine evaluates the condition outside the frames
/// too (in COND, before each iteration), over the iter-arg registers as they
/// are then, which a capture made in a frame no longer reflects.
static bool
capturesLogic(Value atResult,
              analysis::OperatorLibraryAnalysis *operatorLibrary) {
  auto atOp = atResult.getDefiningOp<loopschedule::LoopScheduleAtOp>();
  if (!atOp)
    return false;
  unsigned idx = cast<OpResult>(atResult).getResultNumber();
  if (idx >= atOp.getYieldOp().getNumOperands() ||
      !computedInAt(atOp.getYieldOp().getOperand(idx), atOp, operatorLibrary))
    return false;
  auto seqOp = atOp->getParentOfType<loopschedule::LoopScheduleSequentialOp>();
  if (!seqOp)
    return true;
  auto terminator = cast<loopschedule::LoopScheduleTerminatorOp>(
      seqOp.getScheduleBlock().getTerminator());
  SmallVector<Value> stack{terminator.getCondition()};
  DenseSet<Value> seen;
  while (!stack.empty()) {
    Value v = stack.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (v == atResult)
      return false;
    Operation *def = v.getDefiningOp();
    if (!def || !seqOp->isAncestor(def))
      continue;
    unsigned i = isa<OpResult>(v) ? cast<OpResult>(v).getResultNumber() : 0;
    if (auto at = dyn_cast<loopschedule::LoopScheduleAtOp>(def)) {
      if (i < at.getYieldOp().getNumOperands())
        stack.push_back(at.getYieldOp().getOperand(i));
    } else if (auto frame = dyn_cast<loopschedule::LoopScheduleFrameOp>(def)) {
      auto yield = cast<loopschedule::LoopScheduleYieldOp>(
          frame.getBodyBlock().getTerminator());
      if (i < yield.getNumOperands())
        stack.push_back(yield.getOperand(i));
    } else if (auto ifOp = dyn_cast<loopschedule::LoopScheduleIfOp>(def)) {
      if (Value y = ifYielded(ifOp, i))
        stack.push_back(y);
      stack.push_back(ifOp.getCond());
    } else {
      stack.append(def->operand_begin(), def->operand_end());
    }
  }
  return true;
}

/// The latency of the slow read whose answer an at result is, if it is one.
static std::optional<unsigned> slowReadOf(Value atResult) {
  auto at = cast<loopschedule::LoopScheduleAtOp>(atResult.getDefiningOp());
  Operation *producer = producingOp(
      at.getYieldOp().getOperand(cast<OpResult>(atResult).getResultNumber()));
  if (!producer || !at->isAncestor(producer))
    return std::nullopt;
  return slowReadLatency(producer);
}

/// The cycles past at result `atResult`'s offset its capture latches in:
/// an operator's result's latency (atResultInstanceLatency); 0 for a value
/// computed from an earlier operator result in the cycle that is ready
/// (readsInstanceResultAtReady), the op's only then; else
/// atResultResidualLatency.
static unsigned
atResultCaptureResidual(Value atResult,
                        analysis::OperatorLibraryAnalysis *operatorLibrary) {
  if (std::optional<unsigned> latency =
          atResultInstanceLatency(atResult, operatorLibrary))
    return *latency;
  // A slow read's answer: as it comes.
  if (std::optional<unsigned> latency = slowReadOf(atResult))
    return *latency;
  if (readsInstanceResultAtReady(atResult, operatorLibrary))
    return 0;
  if (capturesLogic(atResult, operatorLibrary))
    return 0;
  return atResultResidualLatency(
      cast<loopschedule::LoopScheduleAtOp>(atResult.getDefiningOp()),
      cast<OpResult>(atResult).getResultNumber(), operatorLibrary);
}

/// True if `v` is a pure zero-latency combinational function of values
/// stable before `frame` started: block arguments, constants, and anything
/// defined outside the frame. The walk crosses at boundaries (at grouping
/// is scheduling; the ops beneath are plain comb) and disqualifies on any
/// load, store, launch, side effect, or non-zero-latency operator in the
/// cone. Such a value holds through EVERY cycle of the frame — including
/// WAIT states, where a launched child owns the ports and every
/// port-derived value moves — so it needs no launch-consumer capture
/// register and imposes no launch-timing bound. The motivating shape is
/// the narrowed runtime bound's sign guard, select(n < 0, 0, trunc(n)),
/// scheduled into the entry frame ahead of a solo pipeline's launch.
static bool
isFrameStableValue(Value v, Operation *frame,
                   analysis::OperatorLibraryAnalysis *operatorLibrary) {
  SmallVector<Value> stack{v};
  DenseSet<Value> seen;
  while (!stack.empty()) {
    Value cur = stack.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    Operation *def = cur.getDefiningOp();
    if (!def)
      continue; // block argument: stable before the frame's cycles
    if (!frame->isAncestor(def))
      continue; // defined before the frame: stable while it runs
    if (auto at = dyn_cast<loopschedule::LoopScheduleAtOp>(def)) {
      // A same-frame at result: the underlying yielded cone decides.
      auto yield = cast<loopschedule::LoopScheduleYieldOp>(
          at.getBodyBlock().getTerminator());
      unsigned idx = cast<OpResult>(cur).getResultNumber();
      if (idx >= yield.getNumOperands())
        return false;
      stack.push_back(yield.getOperand(idx));
      continue;
    }
    if (isa<loopschedule::LoopScheduleLaunchOp, loopschedule::LoadInterface,
            loopschedule::StoreInterface, loopschedule::LoopScheduleLoadOp,
            loopschedule::LoopScheduleStoreOp>(def) ||
        !isMemoryEffectFree(def) || def->hasAttr("loopschedule.binding") ||
        computeOpCycleLatency(def, operatorLibrary) != 0)
      return false;
    for (Value operand : def->getOperands())
      stack.push_back(operand);
  }
  return true;
}

/// The select of a launched child's drives of one memory port over its
/// frame's: the child's while it is active, except in a cycle where only
/// the frame accesses the port. The child is already active in the launch
/// cycle, where the frame's own last-cycle accesses issue too (an embedded
/// child checks its entry condition there). `childEns` / `frameEns` are the
/// port's read and write enables (null where the port has none); without
/// any, the child is selected whenever it is active.
static Value childPortSelect(OpBuilder &b, Location loc, Value childActive,
                             ArrayRef<Value> childEns,
                             ArrayRef<Value> frameEns) {
  auto anyOf = [&](ArrayRef<Value> ens) {
    Value any;
    for (Value en : ens)
      if (en)
        any = any ? comb::OrOp::create(b, loc, any, en).getResult() : en;
    return any;
  };
  Value frameEn = anyOf(frameEns);
  if (!frameEn)
    return childActive;
  Value childFirst = comb::createOrFoldNot(b, loc, frameEn);
  if (Value childEn = anyOf(childEns))
    childFirst = comb::OrOp::create(b, loc, childEn, childFirst);
  return comb::AndOp::create(b, loc, childActive, childFirst);
}

/// Earliest cycle within `frameOp` at which `pipOp`'s child_start may pulse
/// without an iter_arg INIT latching a stale value.
///
/// A same-frame value reaches a launched child through the capture chain
/// `resultNeedsCapture` builds: a producer in `at O` (or anything it feeds
/// combinationally) is register-readable no earlier than cycle O+2, because
/// the deepest capture in its cone latches during O+1. The feedback-register
/// preload in `lowerPipelineChild` samples an init at cycle
/// `start + firstIterArgUseOffset(arg)` and latches it at the END of that
/// cycle, so the value must be readable DURING it:
///
///     start + firstUse >= O + 2
///
/// The SCHEDULE only guarantees the init is COMBINATIONALLY available at
/// `O + operator latency`, which is why this floor is needed. It bites
/// exactly when firstUse is small, i.e. for the induction variable (whose
/// preload depth is forced to 0 because the loop condition reads it
/// unregistered) of a loop with a runtime LOWER bound. Inits that are
/// constants, block args, or frame-external values -- every loop with a
/// static lower bound -- give no constraint at all.
///
/// Deliberately does NOT constrain what the pipeline BODY reads: those
/// crossings are modelled by the scheduler and re-checked by the early
/// child_start peephole's guard (b2).
static unsigned
minLegalLaunchStart(loopschedule::LoopSchedulePipelineOp pipOp,
                    loopschedule::LoopScheduleFrameOp frameOp,
                    analysis::OperatorLibraryAnalysis *operatorLibrary) {
  Operation *launchHolder =
      frameOp.getBodyBlock().findAncestorOpInBlock(*pipOp.getOperation());
  unsigned minStart = 0;
  for (auto [argIdx, init] : llvm::enumerate(pipOp.getInits())) {
    Operation *def = init.getDefiningOp();
    if (!def || !frameOp->isAncestor(def))
      continue; // stable before the frame started
    Operation *top = frameOp.getBodyBlock().findAncestorOpInBlock(*def);
    if (!top || top == launchHolder)
      continue; // inside our own launch: moves with the child
    auto defAt = dyn_cast<LoopScheduleAtOp>(top);
    if (!defAt)
      continue;
    unsigned firstUse = firstIterArgUseOffset(pipOp, argIdx);
    if (firstUse == UINT_MAX)
      continue; // never read
    // Register-readable at O + residual + 1: the capture latches at the
    // end of cycle O + residual (residual 1 = the historical O+2; 0 for a
    // pure-comb load-indirection result, whose capture latches a cycle
    // earlier — see atResultResidualLatency).
    unsigned residual = 1;
    if (def == defAt.getOperation())
      residual = atResultCaptureResidual(init, operatorLibrary);
    unsigned ready = (unsigned)defAt.getOffset() + residual + 1;
    minStart = std::max(minStart, ready > firstUse ? ready - firstUse : 0u);
  }
  return minStart;
}

LogicalResult
LoopScheduleToFSMPass::analyzeLoopNode(const LoopNode &node,
                                       LoopNodeInfo &info) {
  auto seqOp = node.seqOp;
  auto &frames = info.frames;
  // --- Collect frames ---
  for (auto &op : seqOp.getScheduleBlock().getOperations())
    if (auto frameOp = dyn_cast<LoopScheduleFrameOp>(&op))
      frames.push_back(frameOp);

  if (frames.empty())
    return seqOp.emitError("sequential loop has no frames");

  auto terminatorOp =
      cast<LoopScheduleTerminatorOp>(seqOp.getScheduleBlock().getTerminator());
  info.terminatorOp = terminatorOp;

  unsigned numFrames = frames.size();
  info.numFrames = numFrames;
  auto &bodyMultiAccess = info.bodyMultiAccess;
  auto &waitFrameIndices = info.waitFrameIndices;
  auto &launchAtOffsets = info.launchAtOffsets;
  auto &frameLatencies = info.frameLatencies;
  auto &frameCycleOutBase = info.frameCycleOutBase;
  auto &launchStartOffsets = info.launchStartOffsets;
  auto &launchPreArm = info.launchPreArm;

  // Port contention is a BODY-global property, not per-frame: the frames
  // share each port's address/rd_data wires, so two frames that each make a
  // single access to the same port still contend — a later frame's access
  // retargets the port while an earlier frame's load result may still be
  // consumed (its raw rd_data mapping would silently deliver the later
  // access's data). Compute the multi-access set across ALL frames and use
  // it for every frame's SeqPortMuxCtx so each such access gets the
  // gate-muxed drive and the data-valid capture register.
  {
    llvm::DenseMap<std::pair<Value, unsigned>, unsigned> counts;
    // Walk EVERY region of each frame: await-frames keep their post-await
    // work in the `do` region, which getBodyBlock() doesn't cover.
    for (auto frameOp : frames)
      for (Region &region : frameOp->getRegions())
        for (Block &block : region)
          collectFrameAccessCounts(block, counts);
    for (auto &entry : counts)
      if (entry.second > 1)
        bodyMultiAccess.insert(entry.first);
  }

  // Collect the global wait slots — one per launch across all frames,
  // emitted in (frame, at-offset) order. `frameWaitIdx[i]` lists the
  // global wait indices for frame i's launches; `launchAtOffsets[j]`
  // carries launch j's at-offset (= cycle within its frame where
  // child_start pulses).
  auto &frameWaitIdx = info.frameWaitIdx;
  frameWaitIdx.assign(numFrames, {});
  for (unsigned i = 0; i < numFrames; ++i) {
    for (auto &slot : node.frameLaunches[i]) {
      frameWaitIdx[i].push_back((int)waitFrameIndices.size());
      waitFrameIndices.push_back(i);
      unsigned offset = slot.atOffset;
      // --- Late child_start correction (CORRECTNESS, not an optimisation) ---
      // A launch reads its frame-produced operands out of the
      // launch-consumer capture registers, which latch during cycle O+1 for
      // a producer at at-offset O and are register-readable from O+2. The
      // SCHEDULE, by contrast, places a launch as soon as its operands are
      // COMBINATIONALLY available (O + operator latency), which is a cycle
      // or two too early whenever a pipeline iter_arg init comes out of the
      // same frame and is read at a small stage offset. The IV of a loop
      // with a runtime LOWER bound is exactly that case:
      // `for k in range(rowptr[i], rowptr[i+1])` inits its IV from an
      // at-result, and the IV's preload depth is forced to 0 because the
      // loop condition reads it combinationally -- so the preload samples
      // the capture register on the start edge and latches the PREVIOUS
      // outer iteration's bound. Every row then walked from the previous
      // row's base: plausible numbers, silently wrong.
      //
      // Push such a launch to the first legal cycle. Frame cycle states
      // extend to cover it, so the static ops keep their issue/capture
      // cycles. Loops whose inits are constants or frame-external values --
      // i.e. every loop with a static lower bound -- are unaffected, which
      // is why this leaves existing designs bit-identical.
      if (slot.pipIdx >= 0)
        offset = std::max(
            offset, minLegalLaunchStart(node.pipelineChildren[slot.pipIdx],
                                        frames[i], operatorLibrary));
      launchAtOffsets.push_back(offset);
    }
  }
  info.numWaits = waitFrameIndices.size();

  // --- Compute per-frame latencies ---
  // A frame's latency is max(computed latency from its body, max launch
  // at-offset + 1). Frames with no launches use the body-derived
  // latency; frames with launches extend to cover their latest launch.
  frameLatencies.assign(numFrames, 1);
  for (unsigned i = 0; i < numFrames; ++i) {
    frameLatencies[i] = computeFrameLatency(frames[i]);
    for (int j : frameWaitIdx[i])
      frameLatencies[i] = std::max(frameLatencies[i],
                                    launchAtOffsets[(unsigned)j] + 1);
  }
  // Per-frame base index in the FSM's appended cycle-output region.
  frameCycleOutBase.assign(numFrames, -1);
  unsigned &totalCycleOuts = info.totalCycleOuts;
  totalCycleOuts = 0;
  for (unsigned i = 0; i < numFrames; ++i) {
    if (frameLatencies[i] > 1) {
      frameCycleOutBase[i] = (int)totalCycleOuts;
      totalCycleOuts += frameLatencies[i];
    }
  }
  // The cycles a dynamic access may stall in, as lowerSeqDynAccess puts
  // its terms: its issue cycle (the ready stall) and its last budget cycle
  // (the completion stall). The machine gives each its own stall input.
  info.frameCycleStall.assign(numFrames, {});
  for (unsigned i = 0; i < numFrames; ++i) {
    unsigned L = frameLatencies[i];
    auto &stalls = info.frameCycleStall[i];
    stalls.assign(L, false);
    std::function<void(Block &, unsigned)> mark = [&](Block &block,
                                                      unsigned offset) {
      for (Operation &op : block) {
        if (auto ifOp = dyn_cast<LoopScheduleIfOp>(&op)) {
          mark(ifOp.getBody().front(), offset);
          continue;
        }
        if (!isSeqDynAccess(&op))
          continue;
        unsigned lat = getOpCycleLatency(&op);
        unsigned last = std::min(offset + (lat > 0 ? lat - 1 : 0), L - 1);
        stalls[std::min(offset, L - 1)] = true;
        stalls[last] = true;
      }
    };
    for (auto atOp : frames[i].getBodyBlock().getOps<LoopScheduleAtOp>())
      mark(atOp.getBodyBlock(), (unsigned)atOp.getOffset());
  }

  // --- Early child_start peephole ---
  // A pipeline launch scheduled at at-offset K > 0 usually sits there
  // because a same-frame static op produces one of its iter_arg inits
  // (e.g. an accumulator init loaded from memory). But the pipeline does
  // not read an init until the FIRST STAGE THAT USES the corresponding
  // iter_arg (the feedback-register preload in `lowerPipelineChild`
  // samples it on the start pulse delayed by `firstIterArgUseOffset`),
  // so the start pulse can move ahead of the init's ready cycle — often
  // all the way to at-0 — overlapping the pipeline's first stages with
  // the frame's remaining preamble cycles and shaving K - newStart
  // cycles per iteration. The frame keeps its full cycle count
  // (static-op issue/capture cycles are untouched); only the
  // child_start pulse and the child_active window move.
  //
  // Guards:
  //  (a) single-launch frames with a PIPELINE child only (sequential-loop
  //      and call children sample captured inputs from their start),
  //  (b) init timing: newStart + firstUseStage(iter_arg) >= ready cycle
  //      of every same-frame-produced init (ready = the cycle its
  //      launch-consumer capture register is readable),
  //  (c) port disjointness: pipeline stages that would overlap the
  //      frame's cycle states must not touch any (port, binding) the
  //      frame's static ops drive (static addresses are held through the
  //      whole frame by the merge muxes).
  // Alongside the peephole, the same guard data decides PRE-ARM: an
  // eligible pipeline loads its iter-arg inits at the previous
  // invocation's drain edge instead of the launch edge and issues its
  // first datapath cycle IN the launch cycle (see lowerPipelineChild),
  // saving one cycle per invocation. Eligibility here vouches for the
  // FRAME-level timing; the callee still owns the argument mechanics and
  // may decline. Evaluated even for launches at offset 0 (they cannot
  // move earlier but can still pre-arm) and composed AFTER the peephole
  // at whatever offset it chose. Gated on `enable-pipeline-prearm`
  // (default OFF): the child_start state decode this puts on the stage-0
  // CE cone measured −164 ps (vadd-class) / −124 ps (matmul_tiled_n) of
  // WNS, route-dominated — see the option's description in Passes.td.
  launchStartOffsets.assign(launchAtOffsets.begin(),
                            launchAtOffsets.end());
  launchPreArm.assign(launchAtOffsets.size(), false);
  for (unsigned i = 0; i < numFrames; ++i) {
    auto &slots = node.frameLaunches[i];
    if (slots.size() != 1 || slots[0].pipIdx < 0)
      continue;
    unsigned launchIdx = (unsigned)frameWaitIdx[i].front();
    // The scheduled offset AFTER the late-start correction above: the
    // peephole may only move a launch earlier within the window the
    // correction left legal.
    unsigned schedOffset = launchAtOffsets[launchIdx];
    // (d) dynamic-latency accesses in the frame: a variable-latency access
    // (an amc.burst_copy fill, a dyn AXI load) scheduled before the child
    // carries a completion dependence the scheduler encoded as the child's
    // at-offset — the access's done-stall holds its last budget cycle
    // until the access actually completes, and the child sits after that
    // budget precisely so it reads what the access produced. An
    // early-started child escapes the stall (it fires before the stalled
    // cycle is even reached) and overlaps the access: the tiled
    // burst_copy kernel's compute overlapped its fill and read a stale
    // staging buffer. The port-disjointness guard below cannot see this
    // conflict — the access's engine-owned port is a different SSA value
    // from the pipeline's ports even when both back the same ram — so be
    // conservative: any dynamic access in this frame (launch-wrapped or
    // not) keeps the child at its scheduled offset.
    bool hasDynAccess = false;
    frames[i].getBodyBlock().walk([&](Operation *op) {
      if (isa<LoopScheduleSequentialOp, LoopSchedulePipelineOp>(op))
        return WalkResult::skip(); // the child's own body doesn't count
      bool dyn = false;
      if (auto l = dyn_cast<loopschedule::LoadInterface>(op))
        dyn = l.isDynamic();
      else if (auto s = dyn_cast<loopschedule::StoreInterface>(op))
        dyn = s.isDynamic();
      if (!dyn)
        return WalkResult::advance();
      hasDynAccess = true;
      return WalkResult::interrupt();
    });
    if (hasDynAccess)
      continue;
    auto pipOp = node.pipelineChildren[slots[0].pipIdx];
    LoopScheduleFrameOp frameOp = frames[i];
    Block &pipBlock = pipOp.getStagesBlock();

    // (b) earliest legal start from the init-timing constraints;
    // `minStartPreArm` accumulates the one-cycle-tighter issue-at-launch
    // bounds alongside.
    unsigned minStart = 0;
    unsigned minStartPreArm = 0;
    bool analyzable = true;
    for (auto [argIdx, init] : llvm::enumerate(pipOp.getInits())) {
      Operation *def = init.getDefiningOp();
      if (!def || !frameOp->isAncestor(def))
        continue; // defined before the frame — stable, no constraint
      if (isFrameStableValue(init, frameOp, operatorLibrary))
        continue; // pure comb over pre-frame values: live every cycle
      auto defAt = dyn_cast<LoopScheduleAtOp>(def);
      if (!defAt) {
        analyzable = false;
        break;
      }
      Value inner = defAt.getYieldOp()
                        .getOperands()[cast<OpResult>(init).getResultNumber()];
      Operation *producer = inner.getDefiningOp();
      // Only memory loads are modeled (the doitgen-style accumulator
      // init); any other same-frame producer keeps the scheduled offset.
      if (!producer ||
          !isa<loopschedule::HWLoadLoweringInterface>(producer)) {
        analyzable = false;
        break;
      }
      // Load issued at the at's offset; rd_data valid one cycle later and
      // latched into the launch-consumer capture register at the end of
      // that cycle — register-readable the cycle after.
      unsigned ready = (unsigned)defAt.getOffset() + 2;
      // First pipeline stage that reads this iter_arg (shared with the
      // preload-depth computation in lowerPipelineChild).
      unsigned firstUse = firstIterArgUseOffset(pipOp, argIdx);
      if (firstUse == UINT_MAX)
        continue; // init never read
      minStart = std::max(minStart, ready > firstUse ? ready - firstUse : 0);
    }

    // (b2) earliest legal start from the values the pipeline BODY reads.
    // Inits are not the only thing a pipeline consumes from its frame: the
    // stages can reference a same-frame `at` result directly — the hoisted
    // `r: index = idx[i]` gather spelling puts the row index load in the
    // outer frame and reads it from stage 0 to form the inner address.
    // Such a value reaches the child through the launch-consumer capture
    // register, which `resultNeedsCapture` gates on cycle O+1 (O = the
    // producing at's offset), making it register-readable from cycle O+2.
    // A body stage at offset S runs in cycle `start + 1 + S` (child_start
    // pulses in `start`, `pipN_active` is its registered form), so the
    // start pulse must satisfy `start + 1 + S >= O + 2`. Without this the
    // peephole hoisted the launch on top of the load feeding it and the
    // pipeline's FIRST iteration read the PREVIOUS outer iteration's
    // value — one stale element per inner loop, silently.
    Operation *launchHolder =
        frameOp.getBodyBlock().findAncestorOpInBlock(*pipOp.getOperation());
    pipBlock.walk([&](Operation *user) {
      if (!analyzable)
        return;
      for (Value operand : user->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (!def || !frameOp->isAncestor(def))
          continue; // defined before the frame — stable, no constraint
        Operation *defTop =
            frameOp.getBodyBlock().findAncestorOpInBlock(*def);
        if (defTop == launchHolder)
          continue; // inside our own launch: moves with the child
        if (isFrameStableValue(operand, frameOp, operatorLibrary))
          continue; // pure comb over pre-frame values: live every cycle
        auto defAt = dyn_cast_or_null<LoopScheduleAtOp>(defTop);
        // Only `at` results cross from the frame into the child; a
        // producer we cannot place in a cycle keeps the scheduled offset.
        if (!defAt) {
          analyzable = false;
          return;
        }
        // The stage that reads it (users outside any stage `at` count as
        // stage 0, matching `firstIterArgUseOffset`).
        unsigned stage = 0;
        for (Operation *anc = user; anc && anc != pipOp.getOperation();
             anc = anc->getParentOp())
          if (auto stageAt = dyn_cast<LoopScheduleAtOp>(anc)) {
            stage = (unsigned)stageAt.getOffset();
            break;
          }
        // In start-units: a stage at S runs in cycle start+1+S, and the
        // capture is register-readable from cycle O + residual + 1, so
        // start >= O + residual - S. Under PRE-ARM the stage runs one
        // cycle earlier (start+S), so its bound is one cycle tighter.
        // An operator's result is captured when the operator delivers it,
        // its latency after the `at` (atResultInstanceLatency, as the
        // capture itself is gated); gramschmidt's `Q = A / sqrt(nrm)` read
        // the divisor's capture four cycles before the square root filled
        // it.
        unsigned residual = 1;
        if (def == defAt.getOperation())
          residual = atResultCaptureResidual(operand, operatorLibrary);
        unsigned readable = (unsigned)defAt.getOffset() + residual;
        minStart = std::max(minStart, readable > stage ? readable - stage : 0);
        minStartPreArm = std::max(
            minStartPreArm, readable + 1 > stage ? readable + 1 - stage : 0);
      }
    });
    if (!analyzable)
      continue;

    // (e) instance disjointness: the scheduler and binding put the child
    // after its scheduled offset, so a shared operator instance (an
    // (operator, binding) pair; pipelines lower inline, into the frame's
    // module) may serve both the frame's ops and the pipeline's. A frame op
    // on one the pipeline uses must be done with it before the pipeline's
    // first cycle (start + 1, or start under pre-arm): its operation out of
    // the instance, issued and ready, since the pipeline's stall freezes
    // the instance under it and the pipeline's issues would collide with
    // its issue. Runtime adi's pipelined sweep issued its stage-1 add in
    // the cycle of a frame op's on the same instance.
    auto instanceOf =
        [](Operation *op) -> std::optional<std::pair<StringAttr, int64_t>> {
      auto opr = op->getAttrOfType<SymbolRefAttr>("loopschedule.operator");
      auto id = op->getAttrOfType<IntegerAttr>("loopschedule.binding");
      if (!opr || !id)
        return std::nullopt;
      return std::make_pair(opr.getLeafReference(), id.getInt());
    };
    DenseSet<std::pair<StringAttr, int64_t>> pipInstances;
    pipBlock.walk([&](Operation *op) {
      if (auto key = instanceOf(op))
        pipInstances.insert(*key);
    });
    for (auto atOp : frameOp.getBodyBlock().getOps<LoopScheduleAtOp>()) {
      unsigned k = (unsigned)atOp.getOffset();
      atOp->walk<WalkOrder::PreOrder>([&](Operation *op) {
        if (isa<LoopScheduleLaunchOp>(op))
          return WalkResult::skip(); // a child's own ops move with it
        auto key = instanceOf(op);
        if (!key || !pipInstances.contains(*key))
          return WalkResult::advance();
        unsigned done = k + computeOpCycleLatency(op, operatorLibrary);
        minStart = std::max(minStart, done);
        minStartPreArm = std::max(minStartPreArm, done + 1);
        return WalkResult::advance();
      });
    }

    // (c) port disjointness: pipeline stages that would overlap the
    // frame's cycle states must not touch any (port, binding) the
    // frame's static ops drive. Shared by the peephole (window =
    // schedOffset - newStart) and the pre-arm decision (one more cycle
    // of overlap: window + 1).
    DenseSet<std::pair<Value, unsigned>> framePortSet;
    for (auto atOp : frameOp.getBodyBlock().getOps<LoopScheduleAtOp>()) {
      bool isLaunchHolder = llvm::any_of(
          atOp.getBodyBlock(),
          [](Operation &op) { return isa<LoopScheduleLaunchOp>(op); });
      if (isLaunchHolder)
        continue;
      atOp.walk([&](Operation *op) {
        if (auto l = dyn_cast<loopschedule::HWLoadLoweringInterface>(op))
          framePortSet.insert({l.getMemoryValue(), getBindingPort(op)});
        else if (auto s =
                     dyn_cast<loopschedule::HWStoreLoweringInterface>(op))
          framePortSet.insert({s.getMemoryValue(), getBindingPort(op)});
      });
    }
    auto portsDisjoint = [&](unsigned window) {
      bool portConflict = false;
      for (auto stageAt : pipBlock.getOps<LoopScheduleAtOp>()) {
        if ((unsigned)stageAt.getOffset() >= window)
          continue;
        stageAt.walk([&](Operation *op) {
          Value mem;
          if (auto l = dyn_cast<loopschedule::HWLoadLoweringInterface>(op))
            mem = l.getMemoryValue();
          else if (auto s =
                       dyn_cast<loopschedule::HWStoreLoweringInterface>(op))
            mem = s.getMemoryValue();
          else
            return;
          if (framePortSet.contains({mem, getBindingPort(op)}))
            portConflict = true;
        });
      }
      return !portConflict;
    };

    // Peephole move (earlier launch within the legal window).
    unsigned chosenStart = schedOffset;
    if (schedOffset > 0 && minStart < schedOffset &&
        portsDisjoint(schedOffset - minStart)) {
      chosenStart = minStart;
      launchStartOffsets[launchIdx] = minStart;
    }

    // Pre-arm decision at the chosen offset. Only constant inits: a
    // constant is cloned into the module — it cannot be a live cap_N
    // port, whose value would change on the parent's iter_advance edge
    // (the very edge the pre-arm latches on). Non-constant inits also
    // subsume guard (b): a same-frame-produced init is never constant.
    bool allInitsConstant = llvm::all_of(pipOp.getInits(), [](Value v) {
      Operation *def = v.getDefiningOp();
      return def && def->hasTrait<mlir::OpTrait::ConstantLike>();
    });
    if (enablePipelinePreArm && allInitsConstant && !funcHasDynAccess &&
        chosenStart >= minStartPreArm &&
        portsDisjoint(schedOffset - chosenStart + 1))
      launchPreArm[launchIdx] = true;
  }

  // --- Fold a trailing iter-advance-only frame ---
  // SCFToLoopSchedule ends every sequential loop with a frame that only
  // computes the next iter_arg values (e.g. `iv + 1` feeding an
  // iter_arg_update). Those ops are pure comb into the iter_arg
  // registers' D inputs and the frame's results are read only through
  // the terminator (feedback + loop results), both of which use the
  // combinational alias — so the frame needs no FSM state of its own.
  // Folding it fires iter_advance in the previous frame's exit instead,
  // saving one cycle per loop iteration. Bail when the frame produces
  // the loop condition (COND consumes it from a state that would no
  // longer exist), launches children, spans multiple cycles, or touches
  // memory.
  bool &foldLastFrame = info.foldLastFrame;
  if (numFrames >= 2 && frameWaitIdx[numFrames - 1].empty() &&
      frameLatencies[numFrames - 1] == 1) {
    LoopScheduleFrameOp lastFrame = frames[numFrames - 1];
    bool pure = terminatorOp.getCondition().getDefiningOp() !=
                lastFrame.getOperation();
    if (pure) {
      lastFrame.getBodyBlock().walk([&](Operation *op) {
        if (isa<LoopScheduleAtOp, LoopScheduleYieldOp,
                LoopScheduleIterArgUpdateOp>(op))
          return WalkResult::advance();
        if (isMemoryEffectFree(op))
          return WalkResult::advance();
        pure = false;
        return WalkResult::interrupt();
      });
    }
    foldLastFrame = pure;
  }

  // --- Decide the COND bypass ---
  // With the bypass the last state loops straight back into FRAME_0 (or
  // out to DONE) guarded on `cond_next` — the loop condition evaluated on
  // the iter_arg registers' D wires — skipping the per-iteration COND
  // state. That is only sound when the condition is a pure combinational
  // function of the iter_args and loop-invariant values: a load, a
  // launch result, or an operator that lowers to a registered
  // hw.instance would not have its next-iteration value available on the
  // advance edge. Walk the condition's backward slice (through frame/at
  // result indirection) and check every op lowers combinationally.
  auto lowersCombinationally = [&](Operation *op) -> bool {
    if (isFreeArithOp(op))
      return true;
    auto operatorAttr =
        op->getAttrOfType<SymbolRefAttr>("loopschedule.operator");
    if (!operatorLibrary || !operatorAttr)
      return getOpCycleLatency(op) <= 1; // plain-clone fallback path
    StringRef opName = operatorLibrary->getOperatorBySymbol(operatorAttr);
    oplib::HwMatchOp hwMatch = operatorLibrary->getHwMatchOp(opName);
    if (!hwMatch)
      return false;
    for (auto &o : *hwMatch.getBodyBlock())
      if (isa<oplib::HwInstanceOp>(o))
        return false;
    return true;
  };
  info.condBypass = [&]() -> bool {
    SmallVector<Value> stack{terminatorOp.getCondition()};
    DenseSet<Value> visited;
    while (!stack.empty()) {
      Value v = stack.pop_back_val();
      if (!visited.insert(v).second)
        continue;
      if (auto barg = dyn_cast<BlockArgument>(v)) {
        Block *owner = barg.getOwner();
        if (owner == &seqOp.getScheduleBlock())
          continue; // iter_arg — substituted with its feedback wire
        if (auto ownerFrame =
                dyn_cast<LoopScheduleFrameOp>(owner->getParentOp())) {
          // Await-frame body arg: follow the await-yield operand.
          stack.push_back(
              ownerFrame.getAwaitYield().getOperands()[barg.getArgNumber()]);
          continue;
        }
        if (!seqOp->isAncestor(owner->getParentOp()))
          continue; // defined above the loop — invariant
        return false;
      }
      Operation *def = v.getDefiningOp();
      if (!seqOp->isAncestor(def))
        continue; // invariant
      if (auto defFrame = dyn_cast<LoopScheduleFrameOp>(def)) {
        auto yieldOp2 = cast<LoopScheduleYieldOp>(
            defFrame.getBodyBlock().getTerminator());
        stack.push_back(yieldOp2.getOperands()[cast<OpResult>(v)
                                                   .getResultNumber()]);
        continue;
      }
      if (auto defAt = dyn_cast<LoopScheduleAtOp>(def)) {
        stack.push_back(defAt.getYieldOp().getOperands()[cast<OpResult>(v)
                                                             .getResultNumber()]);
        continue;
      }
      if (def->getNumRegions() != 0 || !isMemoryEffectFree(def) ||
          !lowersCombinationally(def))
        return false;
      for (Value o : def->getOperands())
        stack.push_back(o);
    }
    return true;
  }();

  info.entryBypass = info.condBypass && entryInitsReadyAtStart(seqOp);
  return success();
}

LogicalResult LoopScheduleToFSMPass::lowerInlineLoopLevel(
    LevelPlan &plan, fsm::HWInstanceOp fsmInst, OpBuilder &builder,
    Location loc, Block *hwBody, Value clk, Value rst,
    loopschedule::LoopScheduleFuncSequentialOp funcOp,
    ArrayRef<PortArgInfo> memrefArgs, IRMapping &mapping,
    DenseMap<Value, MemPortMapping> &callerMemPorts,
    DenseMap<Value, MemPortMapping> &portContribution,
    SmallVectorImpl<Value> &resultValues, SmallVectorImpl<Value> &resultCombs,
    Value &spanActive, Value &exitEdge) {
  auto *ctx = builder.getContext();
  auto i1 = builder.getI1Type();
  OpBuilder hw(ctx);
  hw.setInsertionPointToEnd(hwBody);
  const LevelSlots &sl = plan.slots;
  const LoopNodeInfo &info = plan.info;
  assert(plan.wires && "level wires must be created before the instance");
  auto res = [&](unsigned idx) { return fsmInst.getResult(idx); };

  // The level-visible port map: the caller's shared per-memory signals
  // (rd_data, handshakes) — the drive fields start empty and fill during
  // frame lowering, then merge into `portContribution`.
  DenseMap<Value, MemPortMapping> localMemPorts;
  for (auto &memInfo : memrefArgs) {
    auto &src = callerMemPorts[memInfo.originalArg];
    auto &dst = localMemPorts[memInfo.originalArg];
    dst.rdData = src.rdData;
    dst.done = src.done;
    dst.wrDone = src.wrDone;
    dst.ready = src.ready;
    dst.holdsRdData = src.holdsRdData;
    dst.rdIdle = src.rdIdle;
    dst.wrIdle = src.wrIdle;
    for (auto &ep : src.extraPorts) {
      PortDrives d;
      d.rdData = ep.rdData;
      dst.extraPorts.push_back(d);
    }
  }
  // Control channels (a `done` level, nothing to drive) are not port
  // arguments; a drain wait in this level's frames (a bare barrier between
  // sibling loops) reads the caller's level, as the function's barrier
  // entries do.
  for (auto &[value, src] : callerMemPorts)
    if (!localMemPorts.count(value) && src.done && !src.rdData && !src.wrDone)
      localMemPorts[value].done = src.done;

  // Level-internal backedges (latches, dyn-access plumbing) resolve in
  // the function module's own region.
  BackedgeBuilder bb(hw, loc);

  // Per-slot done backedges: non-inlined slots alias the machine-input
  // wires; inlined slots get local edges consumed only by the advance
  // logic here.
  SmallVector<Backedge> childDoneBEs;
  {
    unsigned w = 0;
    for (unsigned j = 0; j < info.numWaits; ++j) {
      if (plan.children[j])
        childDoneBEs.push_back(bb.get(i1));
      else
        childDoneBEs.push_back(plan.wires->childDones[w++]);
    }
  }

  LevelEnv env{hw,
               builder,
               ctx,
               i1,
               loc,
               hwBody,
               funcOp->getParentOfType<ModuleOp>(),
               funcOp,
               memrefArgs,
               mapping,
               localMemPorts,
               bb,
               clk,
               rst,
               plan.wires->cond,
               plan.wires->condNext,
               plan.wires->stall,
               childDoneBEs};
  env.fsmFirstIter = res(sl.outFirstIter);
  env.fsmIterAdvance = res(sl.outIterAdvance);
  for (unsigned i = 0; i < info.numFrames; ++i)
    env.fsmFrameActives.push_back(res(sl.outFrameActiveBase + i));
  for (unsigned j = 0; j < info.numWaits; ++j) {
    env.fsmChildStarts.push_back(res(sl.outChildStartBase + j));
    env.fsmChildActives.push_back(res(sl.outChildActiveBase + j));
  }
  Value zero1 = hw::ConstantOp::create(hw, loc, i1, 0);
  env.fsmPostActives.assign(info.numWaits, zero1);
  env.fsmFrameCycleGates.resize(info.numFrames);
  for (unsigned i = 0; i < info.numFrames; ++i) {
    if (info.frameCycleOutBase[i] < 0) {
      env.fsmFrameCycleGates[i].push_back(env.fsmFrameActives[i]);
    } else {
      for (unsigned c = 0; c < info.frameLatencies[i]; ++c)
        env.fsmFrameCycleGates[i].push_back(
            res((unsigned)sl.outCycleBase +
                (unsigned)info.frameCycleOutBase[i] + c));
    }
  }
  env.fsmIssueArms.assign(info.numWaits, Value());
  for (unsigned j = 0; j < info.numWaits; ++j)
    if (sl.outIssueArm[j] >= 0)
      env.fsmIssueArms[j] = res((unsigned)sl.outIssueArm[j]);
  env.plan = &plan;
  env.unifiedInst = fsmInst;
  env.condEntryBE = &plan.wires->condEntry;
  env.cycleStallBEs = &plan.wires->cycleStalls;

  Value iterAdvanceEdge;
  if (failed(lowerLoopLevelBody(*plan.node, plan.info, env, resultValues,
                                resultCombs, iterAdvanceEdge)))
    return failure();

  // Map the loop's results for downstream consumers (registers — stable
  // after the exit). Same-edge consumers use `resultCombs` instead; the
  // caller owns that substitution.
  auto seqOpMut = plan.node->seqOp; // op handles are cheap value copies
  for (auto [r, v] : llvm::zip(seqOpMut.getResults(), resultValues))
    mapping.map(r, v);

  hw.setInsertionPointToEnd(hwBody);
  // The level's merged drives are its contribution to the caller's merge.
  for (auto &memInfo : memrefArgs) {
    auto &mp = localMemPorts[memInfo.originalArg];
    auto &out = portContribution[memInfo.originalArg];
    out.rdData = mp.rdData;
    out.addrs = mp.addrs;
    out.wrData = mp.wrData;
    out.wrEn = mp.wrEn;
    out.rdEn = mp.rdEn;
    out.extraPorts = mp.extraPorts;
    out.done = mp.done;
    out.wrDone = mp.wrDone;
    out.ready = mp.ready;
    out.holdsRdData = mp.holdsRdData;
    out.rdIdle = mp.rdIdle;
    out.wrIdle = mp.wrIdle;
  }

  // spanActive: high whenever the machine is anywhere in this level's
  // states (frames, COND, and every launch span — pipeline WAITs and
  // embedded children drive child_active).
  Value span;
  auto orInto = [&](Value v) {
    if (!v)
      return;
    span = span ? comb::OrOp::create(hw, loc, span, v).getResult() : v;
  };
  for (Value fa : env.fsmFrameActives)
    orInto(fa);
  for (Value ca : env.fsmChildActives)
    orInto(ca);
  if (sl.outCondActive >= 0)
    orInto(res((unsigned)sl.outCondActive));
  spanActive = span ? span : zero1;

  // The exit edge: the one cycle on which the level leaves for good.
  // Read the RESOLVED condition values — a backedge placeholder must not
  // gain uses after its setValue.
  if (info.condBypass) {
    Value notCondNext =
        comb::createOrFoldNot(hw, loc, plan.resolvedCondNext);
    exitEdge = comb::AndOp::create(hw, loc, iterAdvanceEdge, notCondNext);
    // Or it does not go round at all: COND, which it is entered through, says
    // so, and the machine leaves from there (unless the level stalls).
    if (sl.outCondActive >= 0) {
      Value notCond =
          comb::createOrFoldNot(hw, loc, plan.resolvedCondEntry);
      Value skip = comb::AndOp::create(
          hw, loc, res((unsigned)sl.outCondActive), notCond);
      exitEdge = comb::OrOp::create(hw, loc, exitEdge, skip);
    }
  } else {
    Value notCond = comb::createOrFoldNot(hw, loc, plan.resolvedCond);
    exitEdge = comb::AndOp::create(
        hw, loc, res((unsigned)sl.outCondActive), notCond);
  }
  return success();
}

void LoopScheduleToFSMPass::registerLaunchInvariantFrontier(
    Value v, OpBuilder &hw, Block *hwBody, Value clk, Value rst,
    const llvm::DenseSet<Value> &roots, StringRef pfx,
    DenseMap<Value, Value> &regCache, unsigned &regCounter) {
  // stable[value]  : pure function of roots/constants (transaction-stable)
  // depth[value]   : number of non-constant ops in its stable subtree
  DenseMap<Value, bool> stable;
  DenseMap<Value, unsigned> depth;
  std::function<bool(Value)> classify = [&](Value val) -> bool {
    if (auto it = stable.find(val); it != stable.end())
      return it->second;
    // Guard against cycles (backedge placeholders) while recursing.
    stable[val] = false;
    Operation *def = val.getDefiningOp();
    bool ok = false;
    unsigned d = 0;
    if (roots.contains(val)) {
      ok = true;
    } else if (def && def->hasTrait<mlir::OpTrait::ConstantLike>()) {
      ok = true;
    } else if (def && def->getNumRegions() == 0 && def->getNumResults() == 1 &&
               isMemoryEffectFree(def) &&
               (isa<comb::CombDialect>(def->getDialect()) ||
                isa<arith::ArithDialect>(def->getDialect()))) {
      ok = true;
      for (Value o : def->getOperands()) {
        if (!classify(o)) {
          ok = false;
          break;
        }
        d = std::max(d, depth.lookup(o));
      }
      if (ok)
        d += 1;
    }
    stable[val] = ok;
    depth[val] = d;
    return ok;
  };

  // Walk the cone from v through NON-stable ops, collecting the frontier:
  // stable values consumed by non-stable ops (or v itself when stable).
  llvm::SetVector<Value> frontier;
  llvm::SmallVector<Operation *> coneOps;
  llvm::DenseSet<Operation *> visited;
  std::function<void(Value)> walk = [&](Value val) {
    if (classify(val)) {
      frontier.insert(val);
      return;
    }
    Operation *def = val.getDefiningOp();
    // The cone is pure combinational logic. Anything else — machine
    // instances, registers (including a bound register a previous slice
    // already inserted), memory ports — is an OPAQUE LEAF: walking
    // through it would pull unrelated hardware into the rewrite (a
    // previous run's compreg had its own D rewritten to itself this
    // way).
    if (!def || def->getNumRegions() != 0 ||
        !(isa<comb::CombDialect>(def->getDialect()) ||
          isa<arith::ArithDialect>(def->getDialect())) ||
        !visited.insert(def).second)
      return;
    coneOps.push_back(def);
    for (Value o : def->getOperands())
      walk(o);
  };
  walk(v);

  for (Value f : frontier) {
    // A trivial subtree (the raw scalar, or one op over it) gains
    // nothing from a flop; the deep carry-chain cones are the target.
    if (depth.lookup(f) < 2)
      continue;
    Value &reg = regCache[f];
    if (!reg) {
      OpBuilder::InsertionGuard g(hw);
      hw.setInsertionPointToEnd(hwBody);
      Value resetVal = createZeroConstant(hw, f.getLoc(), f.getType());
      reg = seq::CompRegOp::create(
          hw, f.getLoc(), f, clk, rst, resetVal,
          hw.getStringAttr(pfx + "_bound_reg_" +
                           std::to_string(regCounter++)));
    }
    for (Operation *op : coneOps)
      op->replaceUsesOfWith(f, reg);
  }
}

LogicalResult LoopScheduleToFSMPass::lowerLoopLevelBody(
    const LoopNode &node, LoopNodeInfo &info, LevelEnv &env,
    SmallVectorImpl<Value> &resultValues, SmallVectorImpl<Value> &resultCombs,
    Value &iterAdvanceEdgeOut) {
  OpBuilder &hw = env.hw;
  OpBuilder &builder = env.builder;
  Type i1 = env.i1;
  Location loc = env.loc;
  Block *hwBody = env.hwBody;
  ModuleOp moduleOp = env.moduleOp;
  auto funcOp = env.funcOp;
  ArrayRef<PortArgInfo> memrefArgs = env.memrefArgs;
  IRMapping &localMapping = env.localMapping;
  DenseMap<Value, MemPortMapping> &localMemPorts = env.localMemPorts;
  BackedgeBuilder &bb = env.bb;
  Value clk = env.clk, rst = env.rst;
  Backedge condBE = env.condBE, condNextBE = env.condNextBE,
           stallBE = env.stallBE;
  MutableArrayRef<Backedge> childDoneBEs = env.childDoneBEs;
  Value fsmFirstIter = env.fsmFirstIter;
  Value fsmIterAdvance = env.fsmIterAdvance;
  ArrayRef<Value> fsmFrameActives = env.fsmFrameActives;
  ArrayRef<Value> fsmChildStarts = env.fsmChildStarts;
  ArrayRef<Value> fsmChildActives = env.fsmChildActives;
  ArrayRef<Value> fsmPostActives = env.fsmPostActives;
  ArrayRef<SmallVector<Value>> fsmFrameCycleGates = env.fsmFrameCycleGates;
  ArrayRef<Value> fsmIssueArms = env.fsmIssueArms;
  auto seqOp = node.seqOp;
  auto &frames = info.frames;
  auto terminatorOp = info.terminatorOp;
  unsigned numFrames = info.numFrames;
  auto &bodyMultiAccess = info.bodyMultiAccess;
  auto &frameWaitIdx = info.frameWaitIdx;
  auto &frameLatencies = info.frameLatencies;
  auto &launchPreArm = info.launchPreArm;
  bool foldLastFrame = info.foldLastFrame;
  bool condBypass = info.condBypass;
  unsigned numWaits = info.numWaits;
  (void)numWaits;
  SmallVector<std::pair<Value, Value>> seqStallTerms;
  unsigned seqDynCounter = 0;
  // Launch-stable roots for guard-cone registration: the function's
  // scalar inputs as this level sees them (module block args at the
  // function level; capture ports on the outlined-module path — both
  // held stable for the whole transaction).
  llvm::DenseSet<Value> launchStableRoots;
  for (auto arg : funcOp.getArguments())
    if (!isa<MemRefType>(arg.getType()) && hw::isHWValueType(arg.getType()))
      if (Value m = localMapping.lookupOrNull(arg))
        launchStableRoots.insert(m);
  DenseMap<Value, Value> boundRegCache;
  unsigned boundRegCounter = 0;
  // SR-latch every raw child_done so concurrent launches that finish at
  // different cycles all contribute to the WAIT_i AND guard. The latch
  // sets on the raw done (covers both level-held pip_done and
  // 1-cycle-pulse sequential-child done) and resets on the launch's
  // own child_start (next iteration). The wrapper returns a
  // combinational OR of rawDone with the held register, so WAIT_i
  // still sees "done" on the SAME cycle rawDone fires — matching
  // pre-latch timing for single-launch frames while still covering
  // the race case where a concurrent launch finishes early.
  //
  // Register creation is pinned to the module body (hwBody), not the
  // wandering hw.setInsertionPoint during per-frame lowering.
  auto latchDone = [&](Value rawDone, Value childStart,
                       StringRef name) -> Value {
    // Signals:
    //   fed       = (rawDone | reg) & ~childStart     -- combinational
    //   reg_next  = fed
    // The AND-with-~childStart is the crucial reset: when a new
    // iteration begins, childStart pulses and fed goes 0 in that
    // cycle even if rawDone is still held high from the previous
    // iteration (e.g. pip_done, which resets one cycle after
    // child_start fires). Without this reset the register would
    // never clear between iterations for pipelines whose done is a
    // held level, causing WAIT_i to transition immediately on the
    // next iteration.
    OpBuilder savedBuilder(hw.getContext());
    savedBuilder.setInsertionPointToEnd(hwBody);
    Value falseConstHere =
        hw::ConstantOp::create(savedBuilder, loc, i1, 0);
    Backedge nextBE = bb.get(i1);
    auto reg = seq::CompRegOp::create(savedBuilder, loc, Value(nextBE), clk,
                                       rst, falseConstHere,
                                       savedBuilder.getStringAttr(name));
    Value notStart =
        comb::createOrFoldNot(savedBuilder, loc, childStart);
    Value rawOrReg =
        comb::OrOp::create(savedBuilder, loc, rawDone, reg);
    Value fed =
        comb::AndOp::create(savedBuilder, loc, rawOrReg, notStart);
    nextBE.setValue(fed);
    return fed;
  };
  // While stalled (a dynamic access waiting on ready/done), everything
  // that advances with the FSM must hold — the FSM freezes its state, and
  // the module-side registers freeze via CE &= notStall.
  //
  // Every stall term waits in one frame cycle, gated by that cycle's
  // state, so in a cycle only its own terms can be high. What advances in
  // one cycle (a capture, a transition, an op in flight) waits on that
  // cycle's stall alone (`notStallAt`), as Vitis blocks a state on its own
  // I/O: the level's whole stall, an OR over every dynamic access, put
  // every access's handshake on every enable of the level (nussinov: 32
  // terms into 270 enables). `notStallSeq`, the whole stall, stays for
  // what is not tied to a cycle; in any cycle the two agree.
  Backedge allStallBE = bb.get(i1);
  Value notStallSeq = comb::createOrFoldNot(hw, loc, Value(allStallBE));
  llvm::SmallDenseSet<Value> cycleGateSet;
  for (auto &gates : fsmFrameCycleGates)
    cycleGateSet.insert(gates.begin(), gates.end());
  llvm::MapVector<Value, Backedge> gateStallBEs;
  auto stallAt = [&](Value gate) -> Value {
    auto [it, inserted] = gateStallBEs.try_emplace(gate);
    if (inserted)
      it->second = bb.get(i1);
    return it->second;
  };
  DenseMap<Value, Value> notStallAtCache;
  auto notStallAt = [&](Value gate) -> Value {
    if (!gate || !cycleGateSet.contains(gate))
      return notStallSeq;
    Value &cached = notStallAtCache[gate];
    if (!cached) {
      OpBuilder::InsertionGuard g(hw);
      hw.setInsertionPointToEnd(hwBody);
      cached = comb::createOrFoldNot(hw, loc, stallAt(gate));
    }
    return cached;
  };
  // The enable of an op issued in cycle `issue` of frame `frameIdx` and
  // ready `latency` cycles later, in the frame: it freezes while the frame
  // stalls in one of those cycles (null: it outlives the frame).
  auto windowCEOf = [&](unsigned frameIdx, unsigned issue,
                        unsigned latency) -> Value {
    ArrayRef<Value> gates = fsmFrameCycleGates[frameIdx];
    if (issue + latency >= gates.size())
      return Value();
    OpBuilder::InsertionGuard g(hw);
    hw.setInsertionPointToEnd(hwBody);
    SmallVector<Value> stalls;
    for (unsigned c = issue; c <= issue + latency; ++c)
      stalls.push_back(stallAt(gates[c]));
    Value any = stalls.size() == 1
                    ? stalls.front()
                    : (Value)comb::OrOp::create(hw, loc, stalls, false);
    return comb::createOrFoldNot(hw, loc, any);
  };

  // Raw per-trip advance term: the FSM's iter_advance output. When the
  // last state-emitting frame ends in a WAIT there is no state left to
  // host a Moore iter_advance (WAIT has no POST settle state, and
  // asserting iter_advance throughout a multi-cycle WAIT would re-latch
  // the iter_args every cycle) — compute the advance from the WAIT exit
  // condition itself: in-WAIT (a launch is active but no cycle state is)
  // AND every one of the frame's child dones — exactly the FSM's WAIT_i
  // exit guard, so the latch fires on the same edge the state leaves
  // WAIT.
  Value advanceRaw = fsmIterAdvance;
  unsigned lastStateFrame = foldLastFrame ? numFrames - 2 : numFrames - 1;
  if (!frameWaitIdx[lastStateFrame].empty() && env.plan &&
      env.plan->children[(unsigned)frameWaitIdx[lastStateFrame].front()]) {
    // The last frame's launch is an EMBEDDED child level: its done feed
    // (resolved below) is already the exit EDGE — the cycle the machine
    // leaves the child span, zero-trip skip included — so it is the
    // advance term directly, with no in-WAIT gating (there is no WAIT).
    advanceRaw = comb::OrOp::create(
        hw, loc, advanceRaw,
        Value(childDoneBEs[(unsigned)frameWaitIdx[lastStateFrame].front()]));
  } else if (!frameWaitIdx[lastStateFrame].empty()) {
    Value notFrameCycle = comb::createOrFoldNot(
        hw, loc, fsmFrameActives[lastStateFrame]);
    Value inWait = comb::AndOp::create(
        hw, loc,
        fsmChildActives[(unsigned)frameWaitIdx[lastStateFrame].front()],
        notFrameCycle);
    Value allDones;
    for (int j : frameWaitIdx[lastStateFrame]) {
      Value d = Value(childDoneBEs[(unsigned)j]);
      allDones = allDones ? comb::AndOp::create(hw, loc, allDones, d) : d;
    }
    Value advTerm = comb::AndOp::create(hw, loc, inWait, allDones);
    advanceRaw = comb::OrOp::create(hw, loc, advanceRaw, advTerm);
  }
  // The advance EDGE (advance & !stall): the posedge on which the
  // iter_args latch and the state loops back. Also clears the seq-dyn
  // one-shot latches — with the COND bypass, frameActive stays high
  // across back-to-back iterations, so this edge is their only
  // between-iterations reset. A last frame without launches advances in
  // its last cycle, on that cycle's stall.
  Value notStallAdvance =
      frameWaitIdx[lastStateFrame].empty()
          ? notStallAt(fsmFrameCycleGates[lastStateFrame].back())
          : notStallSeq;
  Value iterAdvanceEdge =
      comb::AndOp::create(hw, loc, advanceRaw, notStallAdvance);
  // Clock enable for iter_arg registers: advance exactly once per loop
  // trip. first_iter forces the init load on entry to a new loop
  // invocation (outside the level's frames, where no stall term is high).
  Value ce = comb::OrOp::create(hw, loc, advanceRaw, fsmFirstIter);
  ce = comb::AndOp::create(hw, loc, ce, notStallAdvance);

  // --- Create iter arg registers ---
  // The inits latch on entry (first_iter), so in the level's frames the
  // register holds the iteration's value from the first one on: the frames
  // read it directly, as Vitis reads a loop's phi register, rather than
  // through `first_iter ? init : reg` with a select decoded from every
  // state of the level (nussinov: 4 LUT levels before its loop counter
  // reached the datapath). first_iter is high only outside the frames: in
  // the launching cycle, in COND, and (outlined) in IDLE on start. An
  // outlined level entering past COND evaluates its condition in IDLE on
  // start, over the inits, through the mux; it keeps it.
  bool readIterArgRegs = env.condEntryBE || !info.entryBypass;
  // The condition over the inits, for a level that has a COND state.
  std::optional<Backedge> entryCondBE;
  SmallVector<Value> iterArgRegs;
  for (auto [init, iterArg] :
       llvm::zip(seqOp.getInits(), seqOp.getScheduleBlock().getArguments())) {
    Value mappedInit = localMapping.lookup(init);
    auto regName = hw.getStringAttr(
        node.prefix + "_iter_arg_" + std::to_string(iterArgRegs.size()));
    auto reg = seq::CompRegClockEnabledOp::create(hw, loc, mappedInit, clk, ce,
                                                   rst, mappedInit, regName);
    iterArgRegs.push_back(reg);
    if (readIterArgRegs) {
      localMapping.map(iterArg, reg);
      continue;
    }
    Value muxed = comb::MuxOp::create(hw, loc, fsmFirstIter, mappedInit, reg);
    localMapping.map(iterArg, muxed);
  }

  // --- Per-frame capture gates ---
  // Regular (non-wait) frames latch their yield-op operands into hardware
  // registers at the end of the frame so that later frames read the
  // correctly-held value rather than the combinational expression driven off
  // now-deallocated addresses. For single-cycle regular frames, capture on
  // frame_active_<i>. For multi-cycle regular frames, capture on the last
  // sub-cycle gate. Wait frames (child sequential / pipeline) capture
  // nothing: their results come from child modules whose outputs are already
  // registered.
  SmallVector<Value> frameCaptureGate(numFrames);
  for (unsigned i = 0; i < numFrames; ++i) {
    if (!frameWaitIdx[i].empty())
      continue;
    // A folded last frame has no FSM state (its frame_active output is
    // never driven), and its results are only consumed combinationally
    // through the terminator — skip the dead capture registers.
    if (foldLastFrame && i + 1 == numFrames)
      continue;
    // Freeze under stall: the gate is a held FSM output while stalled, and
    // capturing mid-stall would latch values before a dynamic access's
    // done delivered them.
    frameCaptureGate[i] =
        comb::AndOp::create(hw, loc, fsmFrameCycleGates[i].back(),
                            notStallAt(fsmFrameCycleGates[i].back()));
  }

  // Combinational aliases for frame-result values, captured BEFORE each
  // frame's capture registers rewrite the mapping. Used for wiring the FSM
  // cond input and sequential iter_arg register feedback — both of which
  // must see the current-iteration combinational value, not a one-cycle-
  // lagged register.
  DenseMap<Value, Value> frameResultComb;

  // Per-frame memory port mappings. Each starts with the shared `rdData`
  // from the module's input port so that loads always read the correct port.
  // Per-frame addrs/wrData/wrEn are merged at the end via a priority mux
  // gated on each frame's "alive" signal — the wait-frame memory ops (child
  // launch, child active, post-child stores) must all see their frame as
  // alive, so wait frames use `child_active_j | post_active_j` as their
  // merge selector instead of `frame_active_i` (which is -1 for wait
  // frames).
  SmallVector<DenseMap<Value, MemPortMapping>> perFramePorts(numFrames);
  for (unsigned i = 0; i < numFrames; ++i) {
    for (auto &memInfo : memrefArgs) {
      perFramePorts[i][memInfo.originalArg].rdData =
          localMemPorts[memInfo.originalArg].rdData;
      perFramePorts[i][memInfo.originalArg].done =
          localMemPorts[memInfo.originalArg].done;
      perFramePorts[i][memInfo.originalArg].wrDone =
          localMemPorts[memInfo.originalArg].wrDone;
      perFramePorts[i][memInfo.originalArg].ready =
          localMemPorts[memInfo.originalArg].ready;
      perFramePorts[i][memInfo.originalArg].rdIdle =
          localMemPorts[memInfo.originalArg].rdIdle;
      perFramePorts[i][memInfo.originalArg].wrIdle =
          localMemPorts[memInfo.originalArg].wrIdle;
      perFramePorts[i][memInfo.originalArg].holdsRdData =
          localMemPorts[memInfo.originalArg].holdsRdData;
    }
    // The control channels the level carries (see lowerInlineLoopLevel).
    for (auto &[value, mp] : localMemPorts)
      if (!perFramePorts[i].count(value) && mp.done && !mp.rdData &&
          !mp.wrDone)
        perFramePorts[i][value].done = mp.done;
  }

  // Determine which frame produces the loop condition so we can resolve the
  // condition backedge after lowering that frame.
  Value condTermVal = terminatorOp.getCondition();
  unsigned condFrameIdx = 0;
  for (auto [idx, f] : llvm::enumerate(frames)) {
    if (condTermVal.getDefiningOp() == f.getOperation()) {
      condFrameIdx = idx;
      break;
    }
  }

  // --- Lower frame bodies ---
  // Helper: lower the non-launch ops of a wait frame (frame containing a
  // launch). `at` ops in the same frame execute concurrently with the
  // launched child, gated on `preGate` (the launch-cycle signal). The
  // launch op itself is handled separately by the caller. `postGate` is
  // retained for API symmetry but is not currently applied: this emitter
  // does not place post-launch ops inside a wait frame's body (post-wait
  // work lives in a subsequent frame).
  auto lowerFrameWithChild =
      [&](LoopScheduleFrameOp frame, unsigned frameIdx, Value preGate,
          Value /*postGate*/, DenseMap<Value, MemPortMapping> &framePorts)
      -> LogicalResult {
    bool hasCycleGates = frameLatencies[frameIdx] > 1;
    Block &frameBody = frame.getBodyBlock();

    // Per-port read-completion chain for this frame (see SeqDynCtx).
    DenseMap<Value, Value> framePrevReadSeen;
    DenseMap<Value, Value> frameFwftCaps;

    // Contended-port handling for the static accesses lowered below (see
    // SeqPortMuxCtx). Launched children are excluded by the collector —
    // they drive their own port slots through the child-instance muxing.
    SeqPortMuxCtx seqMux;
    seqMux.multi = bodyMultiAccess;
    for (auto &memInfo : memrefArgs)
      seqMux.registeredMems.insert(memInfo.originalArg);
    seqMux.cycleGates = fsmFrameCycleGates[frameIdx];
    seqMux.clk = clk;
    seqMux.rst = rst;
    seqMux.regPrefix = node.prefix + "_f" + std::to_string(frameIdx);
    SeqPortMuxCtx *seqMuxPtr = seqMux.multi.empty() ? nullptr : &seqMux;

    // Is this at-op's `res` consumed at an at-offset the capture register
    // can actually serve, or inside a launch-holder at-op in the same
    // frame? The register is clocked at `myOffset + 1` and therefore only
    // READABLE from `myOffset + 2` on, so only a consumer that far out
    // needs it; a consumer at exactly `myOffset + 1` keeps the
    // combinational value.
    //
    // That is safe because an at-result's combinational mapping stays
    // valid from `myOffset + 1` through the REST of the frame's cycle
    // states, not just for one cycle: a port with one static access holds
    // its address frame-wide (see SeqPortMuxCtx), a contended port's load
    // result is already a live-bypassed capture register, a dynamic
    // access's result is a completion-clocked `_cap` register, and
    // anything else is a pure function of frame-stable values. What the
    // hold register buys is validity ACROSS the frame boundary — during
    // WAIT_i the launched child owns the port and rd_data moves — which is
    // why a launch-holder consumer still counts at any offset: the child
    // runs after every cycle state of the frame. A frame result counts for
    // the same reason (see readAfterFrame).
    //
    // Is `atResult` a result of the frame that something reads? A wait
    // frame's results get no capture registers of their own, and their
    // consumers run after the child has had the ports.
    auto readAfterFrame = [&](Value atResult) {
      for (OpOperand &use : atResult.getUses())
        if (use.getOwner() == frameBody.getTerminator() &&
            !frame->getResult(use.getOperandNumber()).use_empty())
          return !isFrameStableValue(atResult, frame, operatorLibrary);
      return false;
    };
    // The latency of an at result an operator instance produces. Such a
    // result holds only in its ready cycle: a pipelined unit keeps computing
    // on whatever its inputs show next, and a shared one switches to its
    // next user (who may be reading this very result: a combinational loop
    // through the instance). So it is captured in that cycle and read from
    // the register after it, as lowerFrameBody does.
    auto instanceLatency = [&](Value atResult) {
      return atResultInstanceLatency(atResult, operatorLibrary);
    };
    auto resultNeedsCapture = [&](Value atResult, unsigned myOffset) {
      if (readAfterFrame(atResult))
        return true;
      // The last cycle a consumer may read the value combinationally: an
      // operator's result in the cycle it is ready, a value computed from
      // one read as it became ready, or by logic of the at's own, only in
      // its own (the latter's next-cycle consumer starts from a register).
      unsigned lastLive = myOffset + 1;
      if (std::optional<unsigned> latency = instanceLatency(atResult))
        lastLive = myOffset + *latency;
      else if (std::optional<unsigned> latency = slowReadOf(atResult))
        lastLive = myOffset + *latency;
      else if (readsInstanceResultAtReady(atResult, operatorLibrary) ||
               capturesLogic(atResult, operatorLibrary))
        lastLive = myOffset;
      for (auto *user : atResult.getUsers()) {
        Operation *anc = frameBody.findAncestorOpInBlock(*user);
        if (!anc)
          continue;
        auto otherAt = dyn_cast<LoopScheduleAtOp>(anc);
        if (!otherAt)
          continue;
        if ((unsigned)otherAt.getOffset() > lastLive)
          return true;
        for (auto &op : otherAt.getBodyBlock())
          if (isa<LoopScheduleLaunchOp>(&op) &&
              !isFrameStableValue(atResult, frame, operatorLibrary))
            return true;
      }
      return false;
    };

    // Capture registers created for this frame's at-results, each with the
    // at-offset from which its value is READABLE (the cycle after its
    // clock enable). Applied to `localMapping` lazily — see the flush at
    // the top of the at-op loop — because rewriting the mapping the moment
    // the register is created would hand the register to the at-op that
    // executes in the register's own clock cycle, which reads the value
    // the PREVIOUS loop iteration left behind.
    struct PendingCapture {
      unsigned readableFrom;
      Value atResult;
      Value reg;
    };
    SmallVector<PendingCapture> pendingCaptures;
    auto flushCaptures = [&](unsigned upToOffset) {
      llvm::erase_if(pendingCaptures, [&](const PendingCapture &pc) {
        if (pc.readableFrom > upToOffset)
          return false;
        localMapping.map(pc.atResult, pc.reg);
        return true;
      });
    };

    // Results produced by a dynamic (seqDyn) access in this frame. Their
    // value is already held in a completion-clocked `_cap` register, so the
    // fixed-offset result-capture latch below must NOT re-sample them (it
    // would fire at atOffset+1, before the variable-latency access actually
    // completes, and capture a stale beat).
    llvm::DenseSet<Value> frameSeqDynResults;

    for (auto atOp : frame.getBodyBlock().getOps<LoopScheduleAtOp>()) {
      Block &atBody = atOp.getBodyBlock();
      // Skip launch-holder ats; their child loop is lowered as a module.
      bool isLaunchHolder = false;
      for (auto &op : atBody)
        if (isa<LoopScheduleLaunchOp>(&op)) {
          isLaunchHolder = true;
          break;
        }
      if (isLaunchHolder)
        continue;
      unsigned atOffset = (unsigned)atOp.getOffset();
      // Hand over any capture register that has become readable by this
      // cycle. Everything still pending is a register clocked in THIS
      // cycle or later; this at-op's operands must stay combinational.
      flushCaptures(atOffset);
      // For multi-cycle wait frames, gate each at-K op by its own
      // FRAME_<i>_<K> cycle output; for single-cycle wait frames
      // fsmFrameCycleGates[i][0] is just frame_active_<i>.
      Value atGate =
          hasCycleGates && atOffset < fsmFrameCycleGates[frameIdx].size()
              ? fsmFrameCycleGates[frameIdx][atOffset]
              : preGate;
      // Ops nested in a `loopschedule.if` issue under the AND of their
      // conditions, as in lowerAtBody (`pred` carries the conjunction).
      std::function<LogicalResult(Operation *, Value, Value)> processOp =
          [&](Operation *op, Value gate, Value pred) -> LogicalResult {
        if (isa<LoopScheduleYieldOp, LoopScheduleIterArgUpdateOp,
                LoopScheduleLaunchOp>(op))
          return success();
        if (auto ifOp = dyn_cast<LoopScheduleIfOp>(op)) {
          Value cond = localMapping.lookup(ifOp.getCond());
          Value innerGate = comb::AndOp::create(hw, loc, gate, cond);
          Value innerPred =
              pred ? (Value)comb::AndOp::create(hw, loc, pred, cond) : cond;
          for (auto &nested : ifOp.getBody().front()) {
            if (auto yieldOp = dyn_cast<LoopScheduleYieldOp>(&nested)) {
              for (auto [res, val] :
                   llvm::zip(ifOp.getResults(), yieldOp.getOperands()))
                localMapping.map(res, localMapping.lookup(val));
              continue;
            }
            if (failed(processOp(&nested, innerGate, innerPred)))
              return failure();
          }
          return success();
        }
        if (isSeqDynAccess(op)) {
          SeqDynCtx seqDyn{clk,
                           rst,
                           hwBody,
                           &bb,
                           fsmFrameCycleGates[frameIdx],
                           fsmFrameActives[frameIdx],
                           &seqStallTerms,
                           node.prefix,
                           &seqDynCounter,
                           iterAdvanceEdge,
                           &framePrevReadSeen,
                           &frameFwftCaps};
          Value cycleGate =
              hasCycleGates && atOffset < fsmFrameCycleGates[frameIdx].size()
                  ? fsmFrameCycleGates[frameIdx][atOffset]
                  : Value();
          if (failed(lowerSeqDynAccess(op, hw, localMapping, framePorts, gate,
                                       cycleGate, atOffset, &seqDyn, pred)))
            return failure();
          for (Value r : op->getResults())
            frameSeqDynResults.insert(r);
          return success();
        }
        if (auto loadOp = dyn_cast<loopschedule::HWLoadLoweringInterface>(op)) {
          if (seqMuxPtr)
            seqMuxPtr->cycle = atOffset;
          if (failed(handleHWLoad(loadOp, hw, localMapping, framePorts, gate,
                                  seqMuxPtr)))
            return failure();
          return keepSlowRead(loadOp, hw, localMapping, notStallSeq, clk, rst,
                              "frame_read_" + Twine(frameHoldCounter++));
        }
        if (auto storeOp =
                dyn_cast<loopschedule::HWStoreLoweringInterface>(op)) {
          if (seqMuxPtr)
            seqMuxPtr->cycle = atOffset;
          return handleHWStore(storeOp, hw, localMapping, gate, framePorts,
                               seqMuxPtr);
        }
        unsigned frameCycles =
            hasCycleGates ? fsmFrameCycleGates[frameIdx].size() : 1;
        unsigned latency = computeOpCycleLatency(op, operatorLibrary);
        bool outlivesFrame = atOffset + latency >= frameCycles;
        Value ce = notStallSeq;
        if (!outlivesFrame && hasCycleGates)
          if (Value window = windowCEOf(frameIdx, atOffset, latency))
            ce = window;
        return emitComputeOp(op, hw, localMapping, moduleOp, clk, rst, ce,
                             gate, /*selectGate=*/{}, outlivesFrame);
      };
      for (auto &op : atBody)
        if (failed(processOp(&op, atGate, Value())))
          return failure();
      // Map this at-op's external results from its yield operands *now*,
      // so subsequent at-ops in the same frame (which are processed in
      // order) can use those results. Without this, a later at-op that
      // reads `%prev_at#k` would clone into hw with a dangling operand
      // because the at-result hadn't been bound yet.
      auto atYield = atOp.getYieldOp();
      for (auto [res, val] :
           llvm::zip(atOp.getResults(), atYield.getOperands())) {
        if (localMapping.lookupOrNull(res))
          continue;
        if (auto mapped = localMapping.lookupOrNull(val))
          localMapping.map(res, mapped);
      }
      // An FWFT stream pop's result is the live beat only in its own cycle:
      // every reader after it, the next cycle's included, takes the pop's
      // capture register (see SeqDynCtx::fwftCaps), never the select.
      for (auto [res, val] :
           llvm::zip(atOp.getResults(), atYield.getOperands())) {
        Operation *producer = valueProducer(val);
        if (!producer || producer->getNumResults() != 1)
          continue;
        if (Value cap = frameFwftCaps.lookup(producer->getResult(0)))
          pendingCaptures.push_back({atOffset + 1, res, cap});
      }
      // Latch any at-op result that a later at-op or a launched
      // child reads. The combinational mapping for a load is the
      // memory port's `rd_data`, which is only valid for the single
      // cycle after the load's address is applied; without this
      // capture the consumer reads whatever address the port has
      // moved to next.
      // No early `atOffset + 1 < size` cut here: a result produced in the
      // frame's LAST cycle still needs its capture when its residual is 0
      // (a comb load-indirection settled in the at's own cycle — the enable
      // gate exists), and a launched child then reads the held register in
      // WAIT instead of a comb cone over rd_data that has already moved.
      // The per-result `atOffset + residual` bound below rejects exactly
      // the captures whose enable cycle does not exist, except for a frame
      // result (readAfterFrame), which is latched in the cycle after the
      // frame instead. A single-cycle frame captures those, and a result its
      // launched child reads that settles in the frame's one cycle: an
      // operator instance's output (gemm's `alpha * A[i][k]` on the
      // multiplier a sibling pipeline shares), which the child would
      // otherwise read live for its whole run.
      if (hasCycleGates || llvm::any_of(atOp.getResults(), [&](Value res) {
            return resultNeedsCapture(res, atOffset);
          })) {
        hw.setInsertionPointToEnd(hwBody);
        unsigned numCycles =
            hasCycleGates ? fsmFrameCycleGates[frameIdx].size() : 1;
        // One gate per distinct enable cycle (numCycles: the cycle after
        // the frame), created lazily and shared by every capture that uses
        // it (a per-result AndOp would duplicate the common gate and churn
        // the emitted names for nothing).
        DenseMap<unsigned, Value> captureGates;
        auto getCaptureGate = [&](unsigned cycle) -> Value {
          Value &gate = captureGates[cycle];
          if (gate)
            return gate;
          auto cycleGate = [&](unsigned c) {
            return c == atOffset ? atGate : fsmFrameCycleGates[frameIdx][c];
          };
          if (cycle < numCycles) {
            gate = comb::AndOp::create(hw, loc, cycleGate(cycle),
                                       notStallAt(cycleGate(cycle)));
          } else {
            Value last =
                comb::AndOp::create(hw, loc, cycleGate(numCycles - 1),
                                    notStallAt(cycleGate(numCycles - 1)));
            Value falseConst =
                hw::ConstantOp::create(hw, loc, hw.getI1Type(), 0);
            gate = seq::CompRegClockEnabledOp::create(
                hw, loc, last, clk, notStallSeq, rst, falseConst,
                hw.getStringAttr(node.prefix + "_f" + std::to_string(frameIdx) +
                                 "_at" + std::to_string(atOffset) +
                                 "_capture_gate_delayed"));
          }
          return gate;
        };
        for (auto res : atOp.getResults()) {
          if (!resultNeedsCapture(res, atOffset))
            continue;
          // A dynamic access already latched its data into a stable
          // completion-clocked register; re-capturing at the fixed
          // atOffset+1 cycle would read it before the access completes.
          // The consumer already maps to that register, so leave it be.
          // Likewise through the `loopschedule.if` wrapping a conditional
          // access (nussinov's `seq[i]`, latched 16 cycles early) and a
          // bitcast, both identities on the register.
          Value yielded = atYield.getOperands()[res.getResultNumber()];
          Operation *producer = valueProducer(yielded);
          if (producer && llvm::any_of(producer->getResults(), [&](Value r) {
                return frameSeqDynResults.contains(r);
              }))
            continue;
          Value mapped = localMapping.lookupOrNull(res);
          if (!mapped)
            continue;
          if (!isa<IntegerType>(mapped.getType()))
            continue;
          // The enable cycle is atOffset + residual: 1 for anything the
          // value's cone only settles in during the NEXT cycle (a load's
          // rd_data — the historical timing), 0 for a pure-comb
          // load-indirection result that is already settled during the
          // at's own cycle (see atResultResidualLatency), and an
          // operator's latency for its result. The same residual feeds
          // minLegalLaunchStart, so a launch never samples a capture before
          // its enable has fired.
          unsigned residual = atResultCaptureResidual(res, operatorLibrary);
          // Past the frame's last cycle, a frame result is latched in the
          // cycle after it (WAIT_i's first, or the next frame's when the
          // child is skipped), when the port still shows the frame's read.
          // A consumer may run in that very cycle, so it bypasses the
          // register while it loads.
          unsigned enableCycle = atOffset + residual;
          bool afterFrame = enableCycle >= numCycles;
          if (afterFrame && (enableCycle > numCycles || !readAfterFrame(res)))
            continue;
          Value enable = getCaptureGate(enableCycle);
          Value resetVal = createZeroConstant(hw, loc, mapped.getType());
          auto regName = hw.getStringAttr(
              node.prefix + "_f" + std::to_string(frameIdx) + "_at" +
              std::to_string(atOffset) + "_r" +
              std::to_string(res.getResultNumber()) + "_latched");
          Value latched = seq::CompRegClockEnabledOp::create(
              hw, loc, mapped, clk, enable, rst, resetVal, regName);
          // So does a loop that is entered in the frame's last cycle, which is
          // when it reads its inits and decides if it goes round at all.
          if (afterFrame || (enableCycle + 1 == numCycles &&
                             readOnEntry(
                                 atOp->getParentOfType<LoopScheduleFrameOp>(),
                                 res)))
            latched = comb::MuxOp::create(hw, loc, enable, mapped, latched);
          // Readable the cycle after the enable.
          pendingCaptures.push_back({atOffset + residual + 1, res, latched});
        }
      }
    }
    // Everything left over is readable by the time the frame's own cycle
    // states are done: the frame yield, the launched child (which runs in
    // WAIT_i) and later frames all read the held value.
    flushCaptures(std::numeric_limits<unsigned>::max());
    return success();
  };

  // Map from handle SSA values to the SmallVector of SSA Values produced by
  // the corresponding launched child (after the child instance has been
  // created). Used to resolve `loopschedule.await` operands in later frames.
  DenseMap<Value, SmallVector<Value>> handleValueMap;
  // Child results mapped comb-first for the frame-result section (so a
  // same-edge consumer reads the advance-edge value), then remapped to
  // their registers for every later frame. Flushed per frame iteration.
  SmallVector<std::pair<Value, Value>> pendingResultRemaps;
  // Register -> advance-edge comb alias for the embedded child results of the
  // last frame with states.
  // Consumers that resolve through the await/handle chain end at the
  // REGISTER; a consumer sampling on the child's own exit edge (the
  // enclosing iter-arg feedback) must substitute the alias.
  DenseMap<Value, Value> childResultCombAlias;

  // Helper: process a frame's await region. For each `loopschedule.await`
  // op, map its results to the stashed child outputs from `handleValueMap`.
  // Then forward the await-region's yield operands to the body-region
  // entry-block arguments.
  auto processAwaitRegion = [&](LoopScheduleFrameOp frame,
                                bool sameEdgeFrame = false) {
    for (auto &op : frame.getAwaitBlock().getOperations()) {
      if (auto awaitOp = dyn_cast<LoopScheduleAwaitOp>(&op)) {
        // Gather stashed child values across all handle operands. A
        // SAME-EDGE frame (the folded last frame: its ops are comb into
        // the iter-arg D inputs, sampled on the advance edge) must read
        // an embedded child's ADVANCE-EDGE comb alias, not the register
        // that latches on that very edge.
        SmallVector<Value> childVals;
        for (Value h : awaitOp.getHandles()) {
          auto it = handleValueMap.find(h);
          if (it != handleValueMap.end())
            for (Value v : it->second) {
              if (sameEdgeFrame)
                if (auto aIt = childResultCombAlias.find(v);
                    aIt != childResultCombAlias.end())
                  v = aIt->second;
              childVals.push_back(v);
            }
        }
        // The await says which of them its results are. One that does not:
        // child values may include iter-arg passthrough results that the
        // downstream consumer doesn't want (e.g. a pipeline with
        // `results(counter_next, accumulator)` is followed by
        // `await … -> i32` that only picks up the accumulator). Right-align
        // the await's result list to the tail of the child-value list so
        // those leading iter-arg values fall off.
        unsigned offset = childVals.size() > awaitOp.getNumResults()
                               ? childVals.size() - awaitOp.getNumResults()
                               : 0;
        for (auto [idx, res] : llvm::enumerate(awaitOp.getResults())) {
          unsigned which =
              awaitOp.getFrom() ? (*awaitOp.getFrom())[idx] : offset + idx;
          if (which < childVals.size())
            localMapping.map(res, childVals[which]);
        }
      }
    }
    // Forward yield operands to body-block entry args.
    auto awaitYield = frame.getAwaitYield();
    Block &body = frame.getBodyBlock();
    for (auto [arg, val] :
         llvm::zip(body.getArguments(), awaitYield.getOperands())) {
      if (auto mapped = localMapping.lookupOrNull(val))
        localMapping.map(arg, mapped);
      else
        localMapping.map(arg, val);
    }
  };


  for (auto [frameIdx, frameOp] : llvm::enumerate(frames)) {
    hw.setInsertionPointToEnd(hwBody);

    // Resolve any awaits in the await region before lowering the body.
    // The folded last frame's ops feed the iter-arg D inputs sampled on
    // the ADVANCE edge, so its awaits read comb aliases (see the lambda).
    bool sameEdgeFrame = foldLastFrame && frameIdx + 1 == numFrames;
    processAwaitRegion(frameOp, sameEdgeFrame);

    auto &slots = node.frameLaunches[frameIdx];
    if (!slots.empty()) {
      // Run non-launch-holder at-body ops once for the whole frame (they
      // don't depend on which slot is currently running).
      Value firstSlotStart = fsmChildStarts[frameWaitIdx[frameIdx].front()];
      Value framePostActive =
          fsmPostActives[frameWaitIdx[frameIdx].back()];
      if (failed(lowerFrameWithChild(frameOp, frameIdx,
                                      firstSlotStart, framePostActive,
                                      perFramePorts[frameIdx])))
        return failure();

      auto launches = loopschedule::getLaunchOpsInOrder(frameOp);
      assert(launches.size() == slots.size() &&
             "LoopNode launch slots must match frame's launch count");
      for (auto [slotIdx, slot] : llvm::enumerate(slots)) {
        int waitIdx = frameWaitIdx[frameIdx][slotIdx];
        Value slotChildStart = fsmChildStarts[waitIdx];
        Value slotChildActive = fsmChildActives[waitIdx];
        auto launchOp = launches[slotIdx];
        LevelPlan *inlineChildPlan =
            env.plan ? env.plan->children[(unsigned)waitIdx].get() : nullptr;

        // A blocking dynamic access (e.g. an amc.burst_copy) whose
        // completion budget ends in the state that launches this child may
        // still be draining: the done-stall holds the STATE, but the entry
        // pulse alone would launch the child concurrently with the access.
        // Defer the start until the stall clears, latching the pulse so it
        // is not lost mid-stall. Without an active stall this is a
        // passthrough (fire == the original pulse).
        if (!inlineChildPlan) {
          hw.setInsertionPointToEnd(hwBody);
          Value zero1 = hw::ConstantOp::create(hw, loc, i1, 0);
          auto pendReg = seq::CompRegOp::create(
              hw, loc, zero1, clk, rst, zero1,
              hw.getStringAttr(node.prefix + "_w" + std::to_string(waitIdx) +
                               "_start_pend"));
          Value raw = comb::OrOp::create(hw, loc, slotChildStart,
                                         pendReg.getResult(), false);
          Value fire = comb::AndOp::create(hw, loc, raw, notStallSeq, false);
          Value notFire = comb::createOrFoldNot(hw, loc, fire);
          pendReg->setOperand(
              0, comb::AndOp::create(hw, loc, raw, notFire, false));
          slotChildStart = fire;
        }

        if (inlineChildPlan) {
          auto &childNode = node.children[slot.childIdx];
          auto childSeqOp = childNode.seqOp;
          // EMBEDDED child level: its states already live in the one
          // machine; lower its wrapper hardware here and take its port
          // contribution under this slot's active gate.
          DenseMap<Value, MemPortMapping> childPorts;
          SmallVector<Value> childResultVals, childResultCombs;
          Value childSpan, childExit;
          if (failed(lowerInlineLoopLevel(
                  *inlineChildPlan, env.unifiedInst, builder, loc, hwBody,
                  clk, rst, funcOp, memrefArgs, localMapping, localMemPorts,
                  childPorts, childResultVals, childResultCombs, childSpan,
                  childExit)))
            return failure();

          // Same-edge visibility: THIS frame's result section must read
          // the child's advance-edge values (the enclosing iter-arg
          // feedback latches on the same posedge the child's registers
          // do). Later frames read the registers; the remap below flips
          // the mapping once this frame's comb aliases are captured.
          for (auto [r, comb] :
               llvm::zip(childSeqOp.getResults(), childResultCombs))
            localMapping.map(r, comb);
          for (auto [r, reg] :
               llvm::zip(childSeqOp.getResults(), childResultVals))
            pendingResultRemaps.push_back({r, reg});
          // Only a child whose exit is this level's advance: with a frame's
          // states between them the register has the value by then, and the
          // wire is past it.
          if (frameIdx == lastStateFrame)
            for (auto [reg, comb] :
                 llvm::zip(childResultVals, childResultCombs))
              childResultCombAlias[reg] = comb;

          if (auto launchAt = launchOp->getParentOfType<LoopScheduleAtOp>()) {
            auto atYield = launchAt.getYieldOp();
            for (auto [atRes, yOperand] :
                 llvm::zip(launchAt.getResults(), atYield.getOperands())) {
              if (yOperand == launchOp.getHandle())
                handleValueMap[atRes] = childResultVals;
            }
          }
          handleValueMap[launchOp.getHandle()] = childResultVals;

          // Done feed = the child's exit edge; a bypass entry adds the
          // zero-trip skip (launcher cycle with a false condition — the
          // machine leaves through the skip arm and the wrapper's
          // advance must fire on the same edge).
          hw.setInsertionPointToEnd(hwBody);
          Value feed = childExit;
          if (inlineChildPlan->info.entryBypass) {
            Value launcher = fsmFrameCycleGates[frameIdx].back();
            Value notCond = comb::createOrFoldNot(
                hw, loc, inlineChildPlan->resolvedCondEntry);
            Value skip = comb::AndOp::create(hw, loc, launcher, notCond);
            skip = comb::AndOp::create(hw, loc, skip, notStallAt(launcher));
            feed = comb::OrOp::create(hw, loc, childExit, skip);
          }
          childDoneBEs[waitIdx].setValue(feed);

          // Mux the child's merged drives into this frame's ports under
          // slotChildActive — the embedded states drive that gate.
          for (auto &memInfo : memrefArgs) {
            auto widths = ArrayRef<unsigned>(memInfo.addrWidths);
            bool emitWrite = memInfo.isAmcPort ? memInfo.isWrite : true;
            auto &childMp = childPorts[memInfo.originalArg];
            for (unsigned port = 0; port < memInfo.numPorts; ++port) {
              PortDrivesRef childR = portRef(childMp, port);
              PortDrivesRef portsR =
                  portRef(perFramePorts[frameIdx][memInfo.originalArg], port);
              if (portsR.addrs->size() != widths.size())
                portsR.addrs->assign(widths.size(), Value());
              Value sel = childPortSelect(
                  hw, loc, slotChildActive,
                  {memInfo.requiresRdEn ? *childR.rdEn : Value(),
                   emitWrite ? *childR.wrEn : Value()},
                  {memInfo.requiresRdEn ? *portsR.rdEn : Value(),
                   emitWrite ? *portsR.wrEn : Value()});
              mergeChildPortDrives(hw, loc, clk, rst, sel, slotChildActive,
                                   *childR.addrs, *childR.rdEn, *childR.wrData,
                                   *childR.wrEn, portsR, memInfo.requiresRdEn,
                                   emitWrite);
            }
          }
        } else if (slot.childIdx >= 0) {
          auto &childNode = node.children[slot.childIdx];
          auto childSeqOp = childNode.seqOp;
          // Recursively create child module.
          hw::HWModuleOp childModule;
          SmallVector<Value> childCaptured;
          if (failed(lowerLoopNodeAsModule(childNode, builder, loc, funcOp,
                                            memrefArgs, localMapping,
                                            childModule, childCaptured)))
            return failure();

          // Instantiate child module.
          hw.setInsertionPointToEnd(hwBody);
          SmallVector<Value> childInputs;
          childInputs.push_back(clk);
          childInputs.push_back(rst);
          childInputs.push_back(slotChildStart);
          for (Value cap : childCaptured)
            childInputs.push_back(localMapping.lookup(cap));
          for (auto &memInfo : memrefArgs) {
            bool hasRdInput =
                memInfo.isAmcPort ? memInfo.isRead : true;
            if (!hasRdInput)
              continue;
            auto &callerMp =
                perFramePorts[frameIdx][memInfo.originalArg];
            childInputs.push_back(callerMp.rdData);
            for (unsigned k = 1; k < memInfo.numPorts; ++k) {
              if (k - 1 < callerMp.extraPorts.size())
                childInputs.push_back(callerMp.extraPorts[k - 1].rdData);
              else
                childInputs.push_back(hw::ConstantOp::create(
                    hw, loc, memInfo.elementType, 0));
            }
          }
          // Mirror the loop module's `mem*_done` input order.
          for (auto &memInfo : memrefArgs) {
            if (!memInfo.isAmcPort || !memInfo.hasDone)
              continue;
            auto &callerMp =
                perFramePorts[frameIdx][memInfo.originalArg];
            Value d = callerMp.done
                          ? callerMp.done
                          : hw::ConstantOp::create(hw, loc,
                                                     hw.getI1Type(), 0);
            childInputs.push_back(d);
          }
          // Mirror the loop module's `mem*_wr_done` input order.
          for (auto &memInfo : memrefArgs) {
            if (!memInfo.isAmcPort || !memInfo.hasWrDone)
              continue;
            auto &callerMp =
                perFramePorts[frameIdx][memInfo.originalArg];
            Value d = callerMp.wrDone
                          ? callerMp.wrDone
                          : hw::ConstantOp::create(hw, loc,
                                                     hw.getI1Type(), 0);
            childInputs.push_back(d);
          }
          // Mirror the loop module's `mem*_ready` input order. A missing
          // caller signal ties acceptance high (no backpressure).
          for (auto &memInfo : memrefArgs) {
            if (!memInfo.isAmcPort || !memInfo.hasReady)
              continue;
            auto &callerMp =
                perFramePorts[frameIdx][memInfo.originalArg];
            Value rdy = callerMp.ready
                            ? callerMp.ready
                            : hw::ConstantOp::create(hw, loc,
                                                       hw.getI1Type(), 1);
            childInputs.push_back(rdy);
          }
          // Mirror the loop module's `mem*_rd_idle` / `mem*_wr_idle` input
          // order. Missing caller signals tie the drain high (fence no-op).
          for (auto &memInfo : memrefArgs) {
            if (!memInfo.isAmcPort || !memInfo.hasRdIdle)
              continue;
            auto &callerMp = perFramePorts[frameIdx][memInfo.originalArg];
            Value v = callerMp.rdIdle
                          ? callerMp.rdIdle
                          : hw::ConstantOp::create(hw, loc, hw.getI1Type(), 1);
            childInputs.push_back(v);
          }
          for (auto &memInfo : memrefArgs) {
            if (!memInfo.isAmcPort || !memInfo.hasWrIdle)
              continue;
            auto &callerMp = perFramePorts[frameIdx][memInfo.originalArg];
            Value v = callerMp.wrIdle
                          ? callerMp.wrIdle
                          : hw::ConstantOp::create(hw, loc, hw.getI1Type(), 1);
            childInputs.push_back(v);
          }

          auto childInst = hw::InstanceOp::create(
              hw, loc, childModule,
              hw.getStringAttr(childNode.prefix + "_inst"),
              childInputs, nullptr);

          unsigned outIdx = 0;
          Value childDone = childInst.getResult(outIdx++);
          // OUTLINE BOUNDARY CONTRACT: no combinational path crosses the
          // module boundary. The child's done reaches the machine through
          // a register, cleared on the launch pulse so a previous
          // invocation's held done can never satisfy the new WAIT.
          {
            hw.setInsertionPointToEnd(hwBody);
            Value zero1b = hw::ConstantOp::create(hw, loc, i1, 0);
            Value notStart =
                comb::createOrFoldNot(hw, loc, slotChildStart);
            Value nextV = comb::AndOp::create(hw, loc, childDone, notStart);
            childDone = seq::CompRegOp::create(
                hw, loc, nextV, clk, rst, zero1b,
                hw.getStringAttr(childNode.prefix + "_done_reg"));
          }
          // The latch is only needed when multiple launches in this
          // frame may finish at different cycles — a single-launch
          // frame's WAIT_i samples done on the same cycle the raw
          // signal fires and doesn't risk missing it.
          Value feedDone = (slots.size() > 1)
              ? latchDone(childDone, slotChildStart,
                          childNode.prefix + "_done_latch")
              : childDone;
          childDoneBEs[waitIdx].setValue(feedDone);

          SmallVector<Value> childResultVals;
          for (auto result : childSeqOp.getResults()) {
            Value v = childInst.getResult(outIdx++);
            localMapping.map(result, v);
            childResultVals.push_back(v);
          }
          if (auto launchAt =
                  launchOp->getParentOfType<LoopScheduleAtOp>()) {
            auto atYield = launchAt.getYieldOp();
            for (auto [atRes, yOperand] :
                 llvm::zip(launchAt.getResults(), atYield.getOperands())) {
              if (yOperand == launchOp.getHandle())
                handleValueMap[atRes] = childResultVals;
            }
          }
          handleValueMap[launchOp.getHandle()] = std::move(childResultVals);

          // Mux this child's memory drives into perFramePorts[frameIdx]
          // under slotChildActive, per port. Multiple launches in the
          // same frame mux through cascading under each slot's active
          // signal.
          for (auto &memInfo : memrefArgs) {
            auto widths = ArrayRef<unsigned>(memInfo.addrWidths);
            bool emitWrite = memInfo.isAmcPort ? memInfo.isWrite : true;
            for (unsigned port = 0; port < memInfo.numPorts; ++port) {
              SmallVector<Value> childAddrs;
              for (unsigned d = 0; d < widths.size(); ++d)
                childAddrs.push_back(childInst.getResult(outIdx++));
              Value childRdEn = memInfo.requiresRdEn
                                    ? childInst.getResult(outIdx++)
                                    : Value();
              Value childWrData, childWrEn;
              if (emitWrite) {
                childWrData = childInst.getResult(outIdx++);
                childWrEn = childInst.getResult(outIdx++);
              }
              PortDrivesRef portsR =
                  portRef(perFramePorts[frameIdx][memInfo.originalArg], port);
              if (portsR.addrs->size() != widths.size())
                portsR.addrs->assign(widths.size(), Value());
              Value sel = childPortSelect(
                  hw, loc, slotChildActive, {childRdEn, childWrEn},
                  {memInfo.requiresRdEn ? *portsR.rdEn : Value(),
                   emitWrite ? *portsR.wrEn : Value()});
              // A child whose module ties the port's enables off never
              // accesses it: its address and data outputs are don't-cares.
              if (instanceNeverAccesses(
                      childInst, childModule, childRdEn, childWrEn,
                      memInfo.requiresRdEn ||
                          (memInfo.isAmcPort && !memInfo.isRead))) {
                childAddrs.clear();
                childWrData = Value();
              }
              mergeChildPortDrives(hw, loc, clk, rst, sel, slotChildActive,
                                   childAddrs, childRdEn, childWrData,
                                   childWrEn, portsR, memInfo.requiresRdEn,
                                   emitWrite);
            }
          }
        } else if (slot.pipIdx >= 0) {
          int pipIdx = slot.pipIdx;
          auto pipOp = node.pipelineChildren[pipIdx];
          Value frameChildStart = slotChildStart;
          bool multiSlot = slots.size() > 1;

          // Lower pipeline child (inline in this module). For multi-launch
          // frames the pipeline needs a private mem-port mapping so its
          // muxStageMemPorts (which starts fresh from zero for every
          // memref it touches) doesn't clobber the drives a prior slot
          // has already composed into perFramePorts[frameIdx]; we then
          // mux its drives into perFramePorts under slotChildActive. For
          // single-launch frames the old direct-write path is
          // equivalent and avoids an extra mux layer.
          hw.setInsertionPointToEnd(hwBody);
          Value pipDone;
          std::string pipPrefix =
              node.prefix + "_pip" + std::to_string(pipIdx);
          if (!multiSlot) {
            if (failed(lowerPipelineChild(pipOp, hw, loc, hwBody, localMapping,
                                           clk, rst, frameChildStart,
                                           pipPrefix, pipDone,
                                           perFramePorts[frameIdx],
                                           memrefArgs,
                                           launchPreArm[(unsigned)waitIdx],
                                           fsmIssueArms[(unsigned)waitIdx],
                                           &launchStableRoots)))
              return failure();
          } else {
            // The private map starts with the memory-driven signals only:
            // read data, completions, the acceptance `ready` and the
            // drains. Without `ready` and the drains, a dynamic access
            // would issue unstalled and unfenced, so a posted request the
            // port can't take would be dropped.
            DenseMap<Value, MemPortMapping> slotPorts;
            for (auto &memInfo : memrefArgs) {
              auto &src = perFramePorts[frameIdx][memInfo.originalArg];
              auto &dst = slotPorts[memInfo.originalArg];
              dst.rdData = src.rdData;
              dst.done = src.done;
              dst.wrDone = src.wrDone;
              dst.ready = src.ready;
              dst.holdsRdData = src.holdsRdData;
              dst.rdIdle = src.rdIdle;
              dst.wrIdle = src.wrIdle;
              for (auto &ep : src.extraPorts) {
                PortDrives d;
                d.rdData = ep.rdData;
                dst.extraPorts.push_back(d);
              }
            }
            // Multi-launch frames are never pre-arm-eligible (guard a),
            // so this passes false by construction.
            if (failed(lowerPipelineChild(pipOp, hw, loc, hwBody, localMapping,
                                           clk, rst, frameChildStart,
                                           pipPrefix, pipDone, slotPorts,
                                           memrefArgs,
                                           launchPreArm[(unsigned)waitIdx],
                                           Value(), &launchStableRoots)))
              return failure();
            // Selected as any launched child's drives are: a port this
            // pipeline doesn't access stays with the slots that do, which
            // run alongside it.
            for (auto &memInfo : memrefArgs) {
              auto widths = ArrayRef<unsigned>(memInfo.addrWidths);
              bool emitWrite = memInfo.isAmcPort ? memInfo.isWrite : true;
              auto &slotP = slotPorts[memInfo.originalArg];
              auto &outP = perFramePorts[frameIdx][memInfo.originalArg];
              if (outP.addrs.size() != widths.size())
                outP.addrs.assign(widths.size(), Value());
              Value sel = childPortSelect(
                  hw, loc, slotChildActive,
                  {memInfo.requiresRdEn ? slotP.rdEn : Value(),
                   emitWrite ? slotP.wrEn : Value()},
                  {memInfo.requiresRdEn ? outP.rdEn : Value(),
                   emitWrite ? outP.wrEn : Value()});
              mergeChildPortDrives(hw, loc, clk, rst, sel, slotChildActive,
                                   slotP.addrs, slotP.rdEn, slotP.wrData,
                                   slotP.wrEn, portRef(outP, 0),
                                   memInfo.requiresRdEn, emitWrite);
            }
          }
          // Latch only when this frame runs multiple launches
          // concurrently; for a single-launch frame WAIT_i catches
          // pip_done directly without the extra FF.
          Value feedPipDone = (slots.size() > 1)
              ? latchDone(pipDone, slotChildStart,
                          pipPrefix + "_done_latch")
              : pipDone;
          childDoneBEs[waitIdx].setValue(feedPipDone);

          // Stash pipeline's results under the launch's handle (for any
          // future await-with-value in a later frame). Also propagate through
          // the enclosing at's result(s).
          SmallVector<Value> pipResults;
          for (Value r : pipOp.getResults())
            if (auto m = localMapping.lookupOrNull(r))
              pipResults.push_back(m);
          if (auto launchAt =
                  launchOp->getParentOfType<LoopScheduleAtOp>()) {
            auto atYield = launchAt.getYieldOp();
            for (auto [atRes, yOperand] :
                 llvm::zip(launchAt.getResults(), atYield.getOperands())) {
              if (yOperand == launchOp.getHandle())
                handleValueMap[atRes] = pipResults;
            }
          }
          handleValueMap[launchOp.getHandle()] = std::move(pipResults);
        }
      }
    } else {
      // Regular frame (no child/pipeline launches). Gate stores per issue
      // cycle: ops in each `at K` body get cycleGates[K].
      DenseMap<Value, Value> framePrevReadSeen;
      DenseMap<Value, Value> frameFwftCaps;
      SeqDynCtx seqDyn{clk,
                       rst,
                       hwBody,
                       &bb,
                       fsmFrameCycleGates[frameIdx],
                       fsmFrameActives[frameIdx],
                       &seqStallTerms,
                       node.prefix,
                       &seqDynCounter,
                       iterAdvanceEdge,
                       &framePrevReadSeen,
                       &frameFwftCaps};
      seqDyn.windowCE = [&, frameIdx = frameIdx](unsigned issue,
                                                 unsigned latency) {
        return windowCEOf(frameIdx, issue, latency);
      };
      SeqPortMuxCtx seqMux;
      seqMux.multi = bodyMultiAccess;
      for (auto &memInfo : memrefArgs)
        seqMux.registeredMems.insert(memInfo.originalArg);
      seqMux.cycleGates = fsmFrameCycleGates[frameIdx];
      seqMux.clk = clk;
      seqMux.rst = rst;
      seqMux.regPrefix = node.prefix + "_f" + std::to_string(frameIdx);
      if (failed(lowerFrameBody(&frameOp.getBodyBlock(), hw, localMapping,
                                 fsmFrameCycleGates[frameIdx],
                                 perFramePorts[frameIdx], moduleOp, clk,
                                 rst, &seqDyn,
                                 seqMux.multi.empty() ? nullptr : &seqMux,
                                 /*opCE=*/notStallSeq)))
        return failure();
    }

    // Detect whether this frame contains any memref loads. All memref
    // reads have latency=1 (local hlmems by construction, external ports
    // by the BRAM-port contract): `rd_data` during cycle N reflects the
    // addr from cycle N-1. So during the cycle where frame_active_<i> is
    // high, rd_data is stale (reflecting the prior state's addr). We must
    // capture rd_data ONE CYCLE LATER, when it correctly reflects the addr
    // driven during the frame. For frames without loads, the normal gate
    // works fine.
    bool frameHasMemLoad = false;
    frameOp->walk([&](LoopScheduleLoadOp loadOp) {
      frameHasMemLoad = true;
      return WalkResult::interrupt();
    });

    // Forward each at's external results from its yield operands, so that
    // the frame body yield (whose operands reference at results) can be
    // resolved below. The leaf-frame path already does this inside
    // lowerFrameBody, but the wait-frame paths lowered their ops directly
    // into the module — we need to patch the at-result mapping here.
    for (auto atOp : frameOp.getBodyBlock().getOps<LoopScheduleAtOp>()) {
      auto atYield = atOp.getYieldOp();
      for (auto [res, val] :
           llvm::zip(atOp.getResults(), atYield.getOperands())) {
        if (localMapping.lookupOrNull(res))
          continue;
        if (auto mapped = localMapping.lookupOrNull(val))
          localMapping.map(res, mapped);
      }
    }

    // Map frame results. First save the combinational aliases (keyed on the
    // frameOp result value), then — if this frame has a capture gate —
    // create per-operand hardware registers and point the mapping at those
    // so subsequent frame bodies read the held value instead of a
    // combinational expression driven off now-deallocated memory addresses.
    // Wait frames (childIdx/pipelineIdx >= 0) skip the capture: their yield
    // operands come from the child instance and are already registered.
    // Handle-typed results are skipped entirely: they are scheduling
    // metadata with no HW representation.
    auto yieldOp = cast<LoopScheduleYieldOp>(
        frameOp.getBodyBlock().getTerminator());
    // Propagate handle-typed yields so later frames' awaits can resolve.
    for (auto [result, yVal] :
         llvm::zip(frameOp.getResults(), yieldOp.getOperands())) {
      if (!isHandleType(result.getType()))
        continue;
      auto it = handleValueMap.find(yVal);
      if (it != handleValueMap.end())
        handleValueMap[result] = it->second;
    }
    for (auto [result, yVal] :
         llvm::zip(frameOp.getResults(), yieldOp.getOperands())) {
      if (isHandleType(result.getType()))
        continue;
      Value combVal = localMapping.lookup(yVal);
      frameResultComb[result] = combVal;
      localMapping.map(result, combVal);
    }

    if (frameCaptureGate[frameIdx]) {
      hw.setInsertionPointToEnd(hwBody);
      // If this frame contains a local hlmem load, delay the capture gate
      // by one cycle so we latch rd_data when it's valid (the cycle after
      // the address is applied), not when it's still stale.
      Value captureGate = frameCaptureGate[frameIdx];
      if (frameHasMemLoad) {
        Value falseConstCap =
            hw::ConstantOp::create(hw, loc, hw.getI1Type(), 0);
        captureGate = seq::CompRegClockEnabledOp::create(
            hw, loc, frameCaptureGate[frameIdx], clk, notStallSeq, rst,
            falseConstCap,
            hw.getStringAttr(node.prefix + "_frame" +
                             std::to_string(frameIdx) +
                             "_capture_gate_delayed"));
      }
      for (auto [idx, it] : llvm::enumerate(llvm::zip(
               frameOp.getResults(), yieldOp.getOperands()))) {
        auto [result, yVal] = it;
        if (isHandleType(result.getType()))
          continue;
        Value combVal = frameResultComb[result];
        Value resetVal = createZeroConstant(hw, loc, combVal.getType());
        auto regName = hw.getStringAttr(node.prefix + "_frame" +
                                        std::to_string(frameIdx) + "_r" +
                                        std::to_string(idx));
        Value reg = seq::CompRegClockEnabledOp::create(
            hw, loc, combVal, clk, captureGate, rst, resetVal, regName);
        localMapping.map(result, reg);
      }
    }

    // After lowering the frame that produces the loop condition, wire it
    // into the FSM instance via the condition backedge. Prefer the
    // combinational alias (frameResultComb) over the mapping, which may now
    // point at the post-frame capture register.
    if (frameIdx == condFrameIdx) {
      auto it = frameResultComb.find(condTermVal);
      Value condV = it != frameResultComb.end()
                        ? it->second
                        : localMapping.lookup(condTermVal);
      registerLaunchInvariantFrontier(condV, hw, hwBody, clk, rst,
                                      launchStableRoots, node.prefix,
                                      boundRegCache, boundRegCounter);
      // COND also decides on entry, when the iter-arg registers take the inits
      // only as it ends: over the inits themselves then (below).
      if (env.condEntryBE && !info.entryBypass) {
        entryCondBE = bb.get(i1);
        hw.setInsertionPointToEnd(hwBody);
        condBE.setValue(
            comb::MuxOp::create(hw, loc, fsmFirstIter, *entryCondBE, condV));
      } else {
        condBE.setValue(condV);
      }
      env.resolvedCond = condV;
      if (env.plan)
        env.plan->resolvedCond = condV;
    }

    // Flip embedded children's results from their advance-edge comb
    // aliases (what THIS frame's captures read) to their registers
    // (stable for every later frame).
    for (auto &pr : pendingResultRemaps)
      localMapping.map(pr.first, pr.second);
    pendingResultRemaps.clear();
  }

  // Resolve the stalls: each dynamic access's ready/done stall terms
  // (constant 0 when the loop has none — the FSM then behaves exactly as
  // before). A cycle's stall is its own terms and those gated by no cycle
  // (a one-cycle launching frame's, on the child start), which could be
  // high in any.
  {
    hw.setInsertionPointToEnd(hwBody);
    auto orOf = [&](ArrayRef<Value> terms) -> Value {
      if (terms.empty())
        return hw::ConstantOp::create(hw, loc, i1, 0);
      if (terms.size() == 1)
        return terms.front();
      return comb::OrOp::create(hw, loc, terms, false);
    };
    SmallVector<Value> all, unattributed;
    llvm::MapVector<Value, SmallVector<Value>> byGate;
    for (auto [gate, term] : seqStallTerms) {
      all.push_back(term);
      if (gate && cycleGateSet.contains(gate))
        byGate[gate].push_back(term);
      else
        unattributed.push_back(term);
    }
    Value allStall = orOf(all);
    allStallBE.setValue(allStall);
    auto stallOf = [&](Value gate, ArrayRef<Value> base) {
      SmallVector<Value> terms(base);
      if (auto it = byGate.find(gate); it != byGate.end())
        terms.append(it->second);
      return orOf(terms);
    };
    for (auto &[gate, be] : gateStallBEs)
      be.setValue(stallOf(gate, unattributed));
    if (env.cycleStallBEs) {
      // The machine's: a cycle with an input waits on it; any other state
      // on the level's `stall`, the residual: the unattributed terms and
      // those of a cycle the layout gave no input (none, unless it missed
      // one), which are low outside their cycle.
      llvm::SmallDenseSet<Value> slotted;
      for (auto &[i, c, be] : *env.cycleStallBEs)
        slotted.insert(fsmFrameCycleGates[i][c]);
      SmallVector<Value> residual(unattributed);
      for (auto &[gate, terms] : byGate)
        if (!slotted.contains(gate))
          residual.append(terms);
      for (auto &[i, c, be] : *env.cycleStallBEs)
        be.setValue(stallOf(fsmFrameCycleGates[i][c], residual));
      stallBE.setValue(orOf(residual));
    } else {
      stallBE.setValue(allStall);
    }
  }

  // --- Wire up iter_arg feedback ---
  // iter_arg registers clock on iter_advance (the last frame's last cycle)
  // which is the SAME posedge the frame-capture registers update on. The
  // captured register sees its own pre-edge value on that posedge, which is
  // stale by one iteration; always prefer the combinational alias for the
  // iter_arg D input.
  //
  // The feedback source is the sequential's terminator-result operand for
  // each iter-arg index — that's by definition the value the loop returns
  // at iteration-end and therefore the value the next iteration should
  // start from. Relying on `getIterArgPhaseResult(iterArgUpdates[i])`
  // instead is fragile: when tmp flows across loop levels via the
  // frame-await chain (e.g. test_conv's k-level tmp updated by the
  // launched l-pipeline), the scheduler emits a verifier-satisfying no-op
  // `iter_arg_update %argN = %argN` which makes the phase-result logic
  // point the iter-arg register back at itself and lose the real update.
  auto iterArgUpdates = loopschedule::getIterArgUpdatesInOrder(seqOp);
  auto termResults = terminatorOp.getResults();
  SmallVector<Value> iterArgPhaseResults(iterArgRegs.size());
  for (unsigned i = 0; i < iterArgRegs.size(); ++i) {
    // Prefer the terminator-result operand at this iter-arg index — that's
    // the value the loop returns at iteration-end, which is exactly what
    // the next iteration's iter-arg should hold. BUT not every iter-arg
    // is externally visible: a loop with empty `results()` still carries
    // iter-args for internal counters. For those (i >= termResults.size())
    // fall back to the iter_arg_update's phase result.
    if (i < termResults.size() && termResults[i])
      iterArgPhaseResults[i] = termResults[i];
    else if (auto u = iterArgUpdates[i])
      iterArgPhaseResults[i] = loopschedule::getIterArgPhaseResult(u);
  }
  hw.setInsertionPointToEnd(hwBody);
  SmallVector<Value> iterArgFeedbacks(iterArgRegs.size());
  for (unsigned i = 0; i < iterArgRegs.size(); ++i) {
    Value termArg = iterArgPhaseResults[i];
    auto combIt = frameResultComb.find(termArg);
    Value feedback = combIt != frameResultComb.end()
                         ? combIt->second
                         : localMapping.lookup(termArg);
    // The iter-arg register latches on the advance edge — the same
    // posedge an embedded child's own result registers latch. A feedback
    // that resolved to such a register (through the await/handle chain)
    // would read the PREVIOUS iteration's value; substitute the child's
    // advance-edge comb alias.
    if (auto aliasIt = childResultCombAlias.find(feedback);
        aliasIt != childResultCombAlias.end())
      feedback = aliasIt->second;
    iterArgFeedbacks[i] = feedback;
    Value init = localMapping.lookup(seqOp.getInits()[i]);
    Value muxed = comb::MuxOp::create(hw, loc, fsmFirstIter, init, feedback);
    iterArgRegs[i].getDefiningOp()->setOperand(0, muxed);
  }

  // --- Resolve cond_next ---
  // Re-lower the condition's source slice with every iter_arg mapped to
  // its feedback wire (the value latching on the advance edge). The
  // bypass pre-analysis guaranteed the slice is pure comb of iter_args
  // and loop-invariant values, so emitComputeOp only clones comb ops.
  if (!condBypass) {
    Value zeroCN = hw::ConstantOp::create(hw, loc, i1, 0);
    condNextBE.setValue(zeroCN);
    env.resolvedCondNext = zeroCN;
    if (env.plan)
      env.plan->resolvedCondNext = zeroCN;
    if (env.condEntryBE) {
      env.condEntryBE->setValue(zeroCN); // COND-state level: entry via cond
      if (entryCondBE)
        entryCondBE->setValue(env.resolvedCond);
      if (env.plan)
        env.plan->resolvedCondEntry = env.resolvedCond;
    }
  } else {
    IRMapping condNextMapping;
    std::function<Value(Value)> resolveNext = [&](Value v) -> Value {
      if (Value m = condNextMapping.lookupOrNull(v))
        return m;
      if (auto barg = dyn_cast<BlockArgument>(v)) {
        Block *owner = barg.getOwner();
        if (owner == &seqOp.getScheduleBlock()) {
          Value f = iterArgFeedbacks[barg.getArgNumber()];
          condNextMapping.map(v, f);
          return f;
        }
        if (auto ownerFrame =
                dyn_cast<LoopScheduleFrameOp>(owner->getParentOp());
            ownerFrame && seqOp->isAncestor(ownerFrame)) {
          Value r = resolveNext(
              ownerFrame.getAwaitYield().getOperands()[barg.getArgNumber()]);
          condNextMapping.map(v, r);
          return r;
        }
        Value m = localMapping.lookup(v);
        condNextMapping.map(v, m);
        return m;
      }
      Operation *def = v.getDefiningOp();
      if (!seqOp->isAncestor(def)) {
        Value m = localMapping.lookup(v);
        condNextMapping.map(v, m);
        return m;
      }
      if (auto defFrame = dyn_cast<LoopScheduleFrameOp>(def)) {
        auto yieldOp2 = cast<LoopScheduleYieldOp>(
            defFrame.getBodyBlock().getTerminator());
        Value r = resolveNext(
            yieldOp2.getOperands()[cast<OpResult>(v).getResultNumber()]);
        condNextMapping.map(v, r);
        return r;
      }
      if (auto defAt = dyn_cast<LoopScheduleAtOp>(def)) {
        Value r = resolveNext(defAt.getYieldOp()
                                  .getOperands()[cast<OpResult>(v)
                                                     .getResultNumber()]);
        condNextMapping.map(v, r);
        return r;
      }
      for (Value o : def->getOperands())
        (void)resolveNext(o);
      hw.setInsertionPointToEnd(hwBody);
      if (failed(emitComputeOp(def, hw, condNextMapping, moduleOp, clk, rst,
                               /*opCE=*/{})))
        llvm_unreachable("cond_next slice op failed to lower; the bypass "
                         "pre-analysis admitted a non-comb op");
      return condNextMapping.lookup(v);
    };
    Value cnV = resolveNext(terminatorOp.getCondition());
    registerLaunchInvariantFrontier(cnV, hw, hwBody, clk, rst,
                                    launchStableRoots, node.prefix,
                                    boundRegCache, boundRegCounter);

    // --- REGISTERED EXIT FLAG ---
    // cnV rides the transition guards combinationally: increment ->
    // runtime-bound compare -> guard -> the replicated one-hot state
    // bit, the measured post-route worst path on every axishared row
    // this cone binds. Register it one iteration EARLY instead: on the
    // edge iter-args latch fb(args), load cond(fb(fb(args))) — the exact
    // value the comb cnV would compute during the following iteration —
    // and on the loop-entry edge (first_iter, inits latching) load cnV
    // itself, which at that moment evaluates over the inits through the
    // first_iter mux. Same CE as the iter-arg registers, so the flag
    // moves precisely when they do (stalls included) and the guard's
    // value sequence is UNCHANGED — cycle counts cannot move; the
    // 84-config bit-exactness gate is the proof.
    //
    // The double substitution needs each cond-reachable iter-arg's
    // FEEDBACK slice to be re-lowerable comb (the IV's `i + step`
    // always is). An iter-arg fed by a load or a child level cannot be
    // re-evaluated; if the cond reaches one, keep the comb cnV for this
    // loop — correctness never depends on the flag.
    auto feedbackSliceIsComb = [&](unsigned k) -> bool {
      SmallVector<Value> stack{iterArgPhaseResults[k]};
      DenseSet<Value> seen;
      while (!stack.empty()) {
        Value v = stack.pop_back_val();
        if (!v || !seen.insert(v).second)
          continue;
        if (auto barg = dyn_cast<BlockArgument>(v)) {
          Block *owner = barg.getOwner();
          if (owner == &seqOp.getScheduleBlock())
            continue; // substituted with a built HW value
          if (auto ownerFrame =
                  dyn_cast<LoopScheduleFrameOp>(owner->getParentOp())) {
            stack.push_back(
                ownerFrame.getAwaitYield().getOperands()[barg.getArgNumber()]);
            continue;
          }
          continue; // defined above the loop — an existing HW mapping
        }
        Operation *def = v.getDefiningOp();
        if (!def || !seqOp->isAncestor(def))
          continue;
        if (auto defFrame = dyn_cast<LoopScheduleFrameOp>(def)) {
          stack.push_back(cast<LoopScheduleYieldOp>(
                              defFrame.getBodyBlock().getTerminator())
                              .getOperands()[cast<OpResult>(v)
                                                 .getResultNumber()]);
          continue;
        }
        if (auto defAt = dyn_cast<LoopScheduleAtOp>(def)) {
          stack.push_back(defAt.getYieldOp()
                              .getOperands()[cast<OpResult>(v)
                                                 .getResultNumber()]);
          continue;
        }
        if (def->getNumRegions() != 0 || !isMemoryEffectFree(def) ||
            !(isa<comb::CombDialect>(def->getDialect()) ||
              isa<arith::ArithDialect>(def->getDialect()) ||
              def->hasTrait<mlir::OpTrait::ConstantLike>()))
          return false;
        // An operator that takes the cycles its op issues (a rate core)
        // serves that op alone: it cannot be built again for the slice.
        if (auto operatorAttr =
                def->getAttrOfType<SymbolRefAttr>("loopschedule.operator");
            operatorAttr && operatorLibrary) {
          oplib::HwMatchOp hwMatch = operatorLibrary->getHwMatchOp(
              operatorLibrary->getOperatorBySymbol(operatorAttr));
          if (hwMatch &&
              llvm::any_of(hwMatch.getArgRoles(), [](Attribute role) {
                return cast<StringAttr>(role).getValue() == "valid";
              }))
            return false;
        }
        for (Value o : def->getOperands())
          stack.push_back(o);
      }
      return true;
    };

    // Generic re-lowering of a schedule-level slice with iter-args
    // substituted by `iterVals` (existing HW values).
    auto makeResolver = [&](ArrayRef<Value> iterVals, IRMapping &m,
                            bool &ok) {
      std::function<Value(Value)> resolver = [&, iterVals](Value v) -> Value {
        if (!ok)
          return Value();
        if (Value mm = m.lookupOrNull(v))
          return mm;
        if (auto barg = dyn_cast<BlockArgument>(v)) {
          Block *owner = barg.getOwner();
          if (owner == &seqOp.getScheduleBlock()) {
            Value f = iterVals[barg.getArgNumber()];
            if (!f) {
              ok = false;
              return Value();
            }
            m.map(v, f);
            return f;
          }
          if (auto ownerFrame =
                  dyn_cast<LoopScheduleFrameOp>(owner->getParentOp());
              ownerFrame && seqOp->isAncestor(ownerFrame)) {
            Value r = resolver(
                ownerFrame.getAwaitYield().getOperands()[barg.getArgNumber()]);
            if (r)
              m.map(v, r);
            return r;
          }
          Value mm = localMapping.lookup(v);
          m.map(v, mm);
          return mm;
        }
        Operation *def = v.getDefiningOp();
        if (!seqOp->isAncestor(def)) {
          Value mm = localMapping.lookup(v);
          m.map(v, mm);
          return mm;
        }
        if (auto defFrame = dyn_cast<LoopScheduleFrameOp>(def)) {
          Value r = resolver(cast<LoopScheduleYieldOp>(
                                 defFrame.getBodyBlock().getTerminator())
                                 .getOperands()[cast<OpResult>(v)
                                                    .getResultNumber()]);
          if (r)
            m.map(v, r);
          return r;
        }
        if (auto defAt = dyn_cast<LoopScheduleAtOp>(def)) {
          Value r = resolver(defAt.getYieldOp()
                                 .getOperands()[cast<OpResult>(v)
                                                    .getResultNumber()]);
          if (r)
            m.map(v, r);
          return r;
        }
        for (Value o : def->getOperands())
          if (!resolver(o))
            return Value();
        hw.setInsertionPointToEnd(hwBody);
        if (failed(emitComputeOp(def, hw, m, moduleOp, clk, rst,
                                 /*opCE=*/{}))) {
          ok = false;
          return Value();
        }
        return m.lookup(v);
      };
      return resolver;
    };

    Value condNextDrive = cnV;
    {
      bool flagOk = true;
      // fb2[k]: the feedback slice re-lowered over the CURRENT feedbacks
      // — the value iter-arg k holds after the NEXT advance. Built
      // lazily for the cond-reachable iter-args only.
      SmallVector<Value> iterArgFF(iterArgFeedbacks.size(), Value());
      IRMapping ffMap;
      auto resolveFF = makeResolver(iterArgFeedbacks, ffMap, flagOk);
      for (unsigned k = 0; k < iterArgFeedbacks.size() && flagOk; ++k) {
        if (!feedbackSliceIsComb(k))
          continue; // left null; only fatal if the cond reaches it
        if (!iterArgFeedbacks[k])
          continue;
        iterArgFF[k] = resolveFF(iterArgPhaseResults[k]);
      }
      Value cnFF;
      if (flagOk) {
        IRMapping ff2Map;
        auto resolveCondFF = makeResolver(iterArgFF, ff2Map, flagOk);
        cnFF = resolveCondFF(terminatorOp.getCondition());
      }
      // At entry the flag latches the condition after the first iteration.
      // The frames compute it (cnV) from their values, which at entry are
      // not the inits': the iter-arg registers take the inits only as the
      // launching cycle ends, and what a frame holds from its cycles
      // (capturesLogic) is the last iteration's. The entry's is the feedback
      // slice re-lowered over the inits, then the condition over that.
      Value cnEntry;
      if (flagOk && cnFF) {
        SmallVector<Value> initVals;
        for (Value init : seqOp.getInits())
          initVals.push_back(localMapping.lookup(init));
        SmallVector<Value> iterArgF1(iterArgFeedbacks.size(), Value());
        IRMapping f1Map;
        auto resolveF1 = makeResolver(initVals, f1Map, flagOk);
        for (unsigned k = 0; k < iterArgFeedbacks.size() && flagOk; ++k)
          if (feedbackSliceIsComb(k) && iterArgFeedbacks[k])
            iterArgF1[k] = resolveF1(iterArgPhaseResults[k]);
        cnEntry = Value();
        if (flagOk) {
          IRMapping c1Map;
          auto resolveCond1 = makeResolver(iterArgF1, c1Map, flagOk);
          cnEntry = resolveCond1(terminatorOp.getCondition());
        }
        if (flagOk && cnEntry)
          registerLaunchInvariantFrontier(cnEntry, hw, hwBody, clk, rst,
                                          launchStableRoots, node.prefix,
                                          boundRegCache, boundRegCounter);
      }
      if (flagOk && cnFF && cnEntry) {
        registerLaunchInvariantFrontier(cnFF, hw, hwBody, clk, rst,
                                        launchStableRoots, node.prefix,
                                        boundRegCache, boundRegCounter);
        hw.setInsertionPointToEnd(hwBody);
        Value d = comb::MuxOp::create(hw, loc, fsmFirstIter, cnEntry, cnFF);
        Value zeroF = hw::ConstantOp::create(hw, loc, i1, 0);
        condNextDrive = seq::CompRegClockEnabledOp::create(
            hw, loc, d, clk, ce, rst, zeroF,
            hw.getStringAttr(node.prefix + "_cond_next_reg"));
      } else {
        LLVM_DEBUG(llvm::dbgs()
                   << "[exit-flag] " << node.prefix
                   << ": cond reaches a non-comb feedback; keeping the "
                      "combinational cond_next\n");
      }
    }
    condNextBE.setValue(condNextDrive);
    env.resolvedCondNext = condNextDrive;
    if (env.plan)
      env.plan->resolvedCondNext = condNextDrive;

    // THE ENTRY DECISION, over the INITS. A bypass level's launcher arms
    // used to read the shared per-iteration cond — a compare through the
    // iter-arg mux whose cone had to close timing in EVERY cycle's guard
    // even though entry reads it once. cond_entry is the same slice with
    // iter-args mapped to their inits: for constant inits it is
    // launch-invariant and the frontier registration below turns the
    // whole decision into a flop; for frame-produced inits it is a
    // per-invocation value the capture machinery already holds. In the
    // launcher state first_iter is high, so the old comb cond evaluated
    // over the inits there — the value sequence at the guard is
    // unchanged by construction.
    if (env.condEntryBE) {
      Value ceV;
      {
        bool ok = true;
        SmallVector<Value> initVals;
        for (Value init : seqOp.getInits())
          initVals.push_back(localMapping.lookup(init));
        IRMapping ceMap;
        auto resolveEntry = makeResolver(initVals, ceMap, ok);
        ceV = resolveEntry(terminatorOp.getCondition());
        if (!ok || !ceV)
          ceV = Value();
      }
      if (ceV) {
        registerLaunchInvariantFrontier(ceV, hw, hwBody, clk, rst,
                                        launchStableRoots, node.prefix,
                                        boundRegCache, boundRegCounter);
      } else if (!info.entryBypass) {
        // The slice resisted re-lowering over the inits: the resolved cond
        // reads the registers, as in a later iteration.
        ceV = env.resolvedCond;
      } else {
        // The slice resisted re-lowering over the inits (should not
        // happen under the bypass guarantee). The resolved comb cond reads
        // the iter-arg registers, which take the inits only as the
        // launching cycle ends: it cannot stand in for the entry decision.
        return seqOp.emitOpError(
            "LoopScheduleToFSM: the loop condition could not be evaluated "
            "over the inits for the entry decision");
      }
      env.condEntryBE->setValue(ceV);
      if (entryCondBE)
        entryCondBE->setValue(ceV);
      if (env.plan)
        env.plan->resolvedCondEntry = ceV;
    }
  }

  // Map sequential op results to register values where possible.
  for (auto [idx, result] : llvm::enumerate(seqOp.getResults())) {
    Value termResult = terminatorOp.getResults()[idx];
    bool mapped = false;
    for (unsigned j = 0; j < iterArgPhaseResults.size(); ++j) {
      if (termResult == iterArgPhaseResults[j]) {
        resultValues.push_back(iterArgRegs[j]);
        // The value the register latches ON the advance edge — what a
        // same-edge consumer (an enclosing loop's iter-arg feedback)
        // must read instead of the pre-edge register Q.
        resultCombs.push_back(iterArgFeedbacks[j]);
        mapped = true;
        break;
      }
    }
    if (!mapped) {
      Value v = localMapping.lookup(termResult);
      resultValues.push_back(v);
      auto combIt = frameResultComb.find(termResult);
      resultCombs.push_back(combIt != frameResultComb.end() ? combIt->second
                                                            : v);
    }
  }

  // --- Merge per-frame memory ports ---
  // Build per-frame "alive" signals used by the merge priority mux. Regular
  // frames use their frame_active_<i> (high in every sub-state of
  // FRAME_<i>). Wait frames must cover FRAME+WAIT+POST, and since
  // `frame_active_<i>` is never driven high for wait frames, we OR together
  // child_active_<j> (which spans FRAME and WAIT for that child) and
  // post_active_<j> (POST state).
  hw.setInsertionPointToEnd(hwBody);
  SmallVector<Value> frameMergeSignals(numFrames);
  for (unsigned i = 0; i < numFrames; ++i) {
    // Frame is "alive" on the merge mux during any cycle state
    // (frame_active_<i>) plus — for wait frames — every launch's
    // child_active and post_active so the frame keeps driving its
    // contributed address through the launched child's run.
    Value aliveSoFar = fsmFrameActives[i];
    for (int j : frameWaitIdx[i]) {
      Value slotAlive = comb::OrOp::create(
          hw, loc, fsmChildActives[(unsigned)j], fsmPostActives[(unsigned)j]);
      aliveSoFar = comb::OrOp::create(hw, loc, aliveSoFar, slotAlive);
    }
    frameMergeSignals[i] = aliveSoFar;
  }

  DenseMap<Value, MemPortMapping> mergedMemPorts;
  for (auto &memInfo : memrefArgs)
    mergedMemPorts[memInfo.originalArg].rdData =
        localMemPorts[memInfo.originalArg].rdData;
  mergeStepMemPorts(hw, loc, clk, rst, perFramePorts, frameMergeSignals,
                    memrefArgs, mergedMemPorts);

  // Copy merged ports back into localMemPorts for output construction.
  // For amc ports we also copy `rdEn` so the stall-aware gate built in
  // `lowerPipelineChild` from the per-port `done` handshake propagates
  // through the loop module's `mem*_rd_en` output — without this, the
  // output defaults to 0 and the AMC arbiter never sees a request.
  for (auto &memInfo : memrefArgs) {
    localMemPorts[memInfo.originalArg].addrs =
        mergedMemPorts[memInfo.originalArg].addrs;
    localMemPorts[memInfo.originalArg].wrData =
        mergedMemPorts[memInfo.originalArg].wrData;
    localMemPorts[memInfo.originalArg].wrEn =
        mergedMemPorts[memInfo.originalArg].wrEn;
    if (memInfo.requiresRdEn)
      localMemPorts[memInfo.originalArg].rdEn =
          mergedMemPorts[memInfo.originalArg].rdEn;
  }

  iterAdvanceEdgeOut = iterAdvanceEdge;
  return success();
}

LogicalResult LoopScheduleToFSMPass::lowerLoopNodeAsModule(
    const LoopNode &node, OpBuilder &builder, Location loc,
    loopschedule::LoopScheduleFuncSequentialOp funcOp, ArrayRef<PortArgInfo> memrefArgs,
    IRMapping &parentMapping,
    hw::HWModuleOp &outModule,
    SmallVectorImpl<Value> &capturedVals) {
  // `sharedOperators` / `instanceUniquer` are scoped to the hw.module
  // CURRENTLY being emitted, and this function runs mid-emission of the
  // caller's module. Save the caller's in-progress state and restore it on
  // exit: the child's clear-and-populate must never leak back — a caller
  // op emitted after this returns would join a shared operator instance
  // living inside the CHILD module's region (invalid cross-region IR; the
  // nested-stream two_nests regression), and instance names would collide.
  auto savedShared = std::move(sharedOperators);
  auto savedUniquer = std::move(instanceUniquer);
  auto restoreScopes = llvm::scope_exit([&] {
    sharedOperators = std::move(savedShared);
    instanceUniquer = std::move(savedUniquer);
  });

  auto *ctx = builder.getContext();
  auto seqOp = node.seqOp;
  auto i1 = builder.getI1Type();

  // --- Collect captured values and constants ---
  SmallVector<Value> captured = collectCapturedValues(seqOp);
  capturedVals.assign(captured.begin(), captured.end());

  SmallVector<Operation *> referencedConsts = collectReferencedConstants(seqOp);

  // Collect result types.
  SmallVector<Type> resultTypes;
  for (auto result : seqOp.getResults())
    resultTypes.push_back(result.getType());

  // --- Create the hw.module for this loop ---
  IRMapping localMapping;
  DenseMap<Value, MemPortMapping> localMemPorts;
  unsigned clkIdx, rstIdx, startIdx;

  auto moduleOp = dyn_cast<ModuleOp>(builder.getBlock()->getParentOp());
  if (!moduleOp)
    moduleOp = builder.getBlock()->getParentOp()->getParentOfType<ModuleOp>();
  builder.setInsertionPointToEnd(moduleOp.getBody());

  auto hwMod = createLoopModule(builder, loc, node.prefix, captured, memrefArgs,
                                 resultTypes, localMapping, localMemPorts,
                                 clkIdx, rstIdx, startIdx);
  outModule = hwMod;

  Block *hwBody = hwMod.getBodyBlock();
  Value clk = hwBody->getArgument(clkIdx);
  Value rst = hwBody->getArgument(rstIdx);
  Value startSignal = hwBody->getArgument(startIdx);

  // Reset the per-hw.module instance-name uniquer so generated `hw.instance`
  // sym_names don't collide across nested loop modules.
  instanceUniquer.clear();
  sharedOperators.clear();

  // Clone referenced constants into the module body.
  OpBuilder hw(ctx);
  hw.setInsertionPointToEnd(hwBody);
  for (auto *constOp : referencedConsts) {
    hw.clone(*constOp, localMapping);
  }

  // --- Structural analysis (frames, launches, fold/bypass decisions) ---
  LoopNodeInfo info;
  if (failed(analyzeLoopNode(node, info)))
    return failure();
  auto &frames = info.frames;
  auto terminatorOp = info.terminatorOp;
  unsigned numFrames = info.numFrames;
  auto &bodyMultiAccess = info.bodyMultiAccess;
  auto &waitFrameIndices = info.waitFrameIndices;
  auto &launchAtOffsets = info.launchAtOffsets;
  auto &frameWaitIdx = info.frameWaitIdx;
  unsigned numWaits = info.numWaits;
  auto &frameLatencies = info.frameLatencies;
  auto &frameCycleOutBase = info.frameCycleOutBase;
  unsigned totalCycleOuts = info.totalCycleOuts;
  auto &launchStartOffsets = info.launchStartOffsets;
  auto &launchPreArm = info.launchPreArm;
  bool foldLastFrame = info.foldLastFrame;
  bool condBypass = info.condBypass;

  // --- Create FSM machine ---
  // Every pre-armed launch (solo in its frame, but a machine may host
  // several such frames) gets a registered issue-arm output, appended
  // in launch order.
  unsigned numPreArms = llvm::count(launchPreArm, true);
  std::string fsmName = node.prefix + "_fsm";
  builder.setInsertionPointToEnd(moduleOp.getBody());
  (void)createSequentialFSM(builder, loc, fsmName, numFrames, waitFrameIndices,
                            launchAtOffsets, launchStartOffsets,
                            frameLatencies, foldLastFrame, condBypass,
                            condBypass && entryInitsReadyAtStart(seqOp),
                            launchPreArm);

  // --- Create FSM instance with backedges ---
  hw.setInsertionPointToEnd(hwBody);
  BackedgeBuilder bb(hw, loc);

  Backedge condBE = bb.get(i1);
  // cond re-evaluated on the iter_arg feedback wires; resolved after the
  // feedback values exist (constant 0 when the bypass is off).
  Backedge condNextBE = bb.get(i1);

  // One backedge per wait step for its child_done input.
  SmallVector<Backedge> childDoneBEs;
  childDoneBEs.reserve(numWaits);
  for (unsigned j = 0; j < numWaits; ++j)
    childDoneBEs.push_back(bb.get(i1));

  // Stall input: OR of the per-dynamic-access ready/done stall terms
  // collected while lowering frame bodies (resolved below).
  Backedge stallBE = bb.get(i1);
  SmallVector<Value> seqStallTerms;
  unsigned seqDynCounter = 0;
  // Launch-stable roots for guard-cone registration: the function's
  // scalar inputs as this level sees them (module block args at the
  // function level; capture ports on the outlined-module path — both
  // held stable for the whole transaction).
  llvm::DenseSet<Value> launchStableRoots;
  for (auto arg : funcOp.getArguments())
    if (!isa<MemRefType>(arg.getType()) && hw::isHWValueType(arg.getType()))
      if (Value m = localMapping.lookupOrNull(arg))
        launchStableRoots.insert(m);
  DenseMap<Value, Value> boundRegCache;
  unsigned boundRegCounter = 0;

  // Build instance inputs: start, cond, cond_next, child_done_0..C-1,
  // stall.
  SmallVector<Value> instInputs;
  instInputs.push_back(startSignal);
  instInputs.push_back(Value(condBE));
  instInputs.push_back(Value(condNextBE));
  for (auto &be : childDoneBEs)
    instInputs.push_back(Value(be));
  instInputs.push_back(Value(stallBE));

  // Result types: done, first_iter, iter_advance,
  //               frame_active_0..N-1, child_start_0..C-1,
  //               child_active_0..C-1, post_active_0..C-1,
  //               frame_cycle_<i>_<c>...
  unsigned numFsmResults = 3 + numFrames + 3 * numWaits + totalCycleOuts;
  SmallVector<Type> resTys(numFsmResults + numPreArms, i1);
  auto inst = fsm::HWInstanceOp::create(
      hw, loc, resTys, hw.getStringAttr(fsmName + "_inst"),
      hw.getAttr<FlatSymbolRefAttr>(fsmName), instInputs, clk, rst);
  // Per-launch registered issue arms, appended after the base results in
  // launch order.
  SmallVector<Value> fsmIssueArms(numWaits, Value());
  {
    unsigned armIdx = numFsmResults;
    for (auto [j, pa] : llvm::enumerate(launchPreArm))
      if (pa)
        fsmIssueArms[j] = inst.getResult(armIdx++);
  }

  Value fsmDone = inst.getResult(0);
  Value fsmFirstIter = inst.getResult(1);
  Value fsmIterAdvance = inst.getResult(2);
  SmallVector<Value> fsmFrameActives(numFrames);
  for (unsigned i = 0; i < numFrames; ++i)
    fsmFrameActives[i] = inst.getResult(3 + i);
  SmallVector<Value> fsmChildStarts(numWaits);
  for (unsigned j = 0; j < numWaits; ++j)
    fsmChildStarts[j] = inst.getResult(3 + numFrames + j);
  SmallVector<Value> fsmChildActives(numWaits);
  for (unsigned j = 0; j < numWaits; ++j)
    fsmChildActives[j] = inst.getResult(3 + numFrames + numWaits + j);
  SmallVector<Value> fsmPostActives(numWaits);
  for (unsigned j = 0; j < numWaits; ++j)
    fsmPostActives[j] = inst.getResult(3 + numFrames + 2 * numWaits + j);

  // --- Level body (shared with the inline path) ---
  // Per-frame per-cycle gates. For single-cycle frames the gate vector
  // contains just the frame's overall frame_active signal; for multi-cycle
  // frames it contains the L_i dedicated frame_cycle_<i>_<c> outputs.
  unsigned cycleOutOffset = 3 + numFrames + 3 * numWaits;
  SmallVector<SmallVector<Value>> fsmFrameCycleGates(numFrames);
  for (unsigned i = 0; i < numFrames; ++i) {
    if (frameCycleOutBase[i] < 0) {
      fsmFrameCycleGates[i].push_back(fsmFrameActives[i]);
    } else {
      for (unsigned c = 0; c < frameLatencies[i]; ++c)
        fsmFrameCycleGates[i].push_back(inst.getResult(
            cycleOutOffset + (unsigned)frameCycleOutBase[i] + c));
    }
  }

  LevelEnv env{hw,       builder,  ctx,      i1,          loc,
               hwBody,   moduleOp, funcOp,   memrefArgs,  localMapping,
               localMemPorts,      bb,       clk,         rst,
               condBE,   condNextBE,         stallBE,     childDoneBEs};
  env.fsmFirstIter = fsmFirstIter;
  env.fsmIterAdvance = fsmIterAdvance;
  env.fsmFrameActives = fsmFrameActives;
  env.fsmChildStarts = fsmChildStarts;
  env.fsmChildActives = fsmChildActives;
  env.fsmPostActives = fsmPostActives;
  env.fsmFrameCycleGates = fsmFrameCycleGates;
  env.fsmIssueArms = fsmIssueArms;
  SmallVector<Value> resultValues, resultCombs;
  Value iterAdvanceEdge;
  if (failed(lowerLoopLevelBody(node, info, env, resultValues, resultCombs,
                                iterAdvanceEdge)))
    return failure();

  // --- Build module output ---
  hw.setInsertionPointToEnd(hwBody);
  // Early done: the loop is finished exactly when it takes an advance
  // edge with a false next-condition — one cycle before the FSM's Moore
  // DONE output. Cutting done through on that edge lets the parent's
  // WAIT exit a cycle earlier per invocation. Both operands already
  // exist (no new logic depth beyond one AND/OR).
  //
  // Only sound when the loop's results are dead: the advance edge is the
  // SAME posedge the result (iter_arg) registers latch their final
  // values, so a parent that consumed our results on its own advance
  // edge would read the pre-edge (stale) value. Loops whose results feed
  // downstream consumers keep the Moore DONE (one settle cycle).
  bool resultsDead = llvm::none_of(seqOp.getResults(), [](Value r) {
    return loopScheduleValueConsumed(r);
  });
  Value moduleDone = fsmDone;
  if (condBypass && resultsDead) {
    Value notCondNext =
        comb::createOrFoldNot(hw, loc, env.resolvedCondNext);
    Value earlyDone =
        comb::AndOp::create(hw, loc, iterAdvanceEdge, notCondNext);
    moduleDone = comb::OrOp::create(hw, loc, fsmDone, earlyDone);
  }
  buildLoopModuleOutput(hw, loc, localMemPorts, memrefArgs, moduleDone,
                         resultValues);

  return success();
}

//===----------------------------------------------------------------------===//
// Pipeline child lowering (for pipelines nested inside sequential loops)
//===----------------------------------------------------------------------===//

/// Inline each `loopschedule.launch` + `loopschedule.expect` pair in a
/// pipeline body so the FSM lowering sees the same shape it had pre-
/// Phase 2 (the scheduler wraps dynamic ops; the FSM unwraps them here).
/// The launch's single body op is moved to the launch's position, the
/// launch + its inner yield are erased, and the expect is replaced by
LogicalResult LoopScheduleToFSMPass::lowerPipelineChild(
    LoopSchedulePipelineOp pipOp, OpBuilder &builder, Location loc,
    Block *hwBody, IRMapping &mapping, Value clk, Value rst,
    Value startSignal, StringRef namePrefix, Value &doneSignal,
    DenseMap<Value, MemPortMapping> &memPorts,
    ArrayRef<PortArgInfo> memrefArgs, bool allowPreArm, Value preArmIssue,
    const llvm::DenseSet<Value> *launchStableRoots) {
  // Phase 3B: before the scheduler's launch/expect pairs are inlined
  // away, snapshot the info the stall logic needs from each expect.
  // Every expect marks a point where a dynamic-latency op's result is
  // consumed — its `destStageOffset` is the cycle the FSM plans to see
  // the value, and its `portValue` identifies the memory port whose
  // `done` signal gates pipeline advance. After `inlineLaunchExpectPairs`
  // runs, the launch/expect ops are gone, so we must capture this first.
  struct ExpectInfo {
    unsigned destStageOffset;
    unsigned issueStageOffset;
    bool isLoad;
    Value portValue;
    // The wrapped op, and for a predicated pair (a load under an `if`) the
    // launch's condition, in its issue stage, and the expect's, the same
    // carried to its stage (read from the `if`s inlining leaves, after it
    // has rebuilt the stages). Null for one every iteration makes.
    Operation *payload = nullptr;
    Value issuePredicate = nullptr;
    Value destPredicate = nullptr;
  };
  SmallVector<ExpectInfo> expectInfos;
  // Each dynamic load's expect stage. Inlining keeps the load (in its issue
  // stage) and drops the expect, whose stage is the one cycle the load's
  // value, its expect FIFO's head, is that load's own response.
  DenseMap<Operation *, unsigned> dynLoadExpectStage;
  pipOp.walk([&](LoopScheduleExpectOp expectOp) {
    auto dest = expectOp->getParentOfType<LoopScheduleAtOp>();
    if (!dest)
      return;
    auto launch = expectOp.getLaunchOp();
    if (!launch)
      return;
    auto issue = launch->getParentOfType<LoopScheduleAtOp>();
    if (!issue)
      return;
    Operation *payload = nullptr;
    for (Operation &op : launch.getBody().front()) {
      if (isa<LoopScheduleYieldOp>(op))
        continue;
      payload = &op;
      break;
    }
    if (!payload)
      return;
    // Dynamic loads and dynamic stores are both wrapped in launch/expect; the
    // stall machinery only needs the memory port value, which both interfaces
    // expose. Loads additionally get a small data FIFO (see below).
    Value memVal;
    bool isLoad = false;
    if (auto loadIface = dyn_cast<HWLoadLoweringInterface>(payload)) {
      memVal = loadIface.getMemoryValue();
      isLoad = true;
    } else if (auto storeIface = dyn_cast<HWStoreLoweringInterface>(payload)) {
      memVal = storeIface.getMemoryValue();
    } else {
      return;
    }
    expectInfos.push_back({(unsigned)dest.getOffset(),
                           (unsigned)issue.getOffset(), isLoad, memVal,
                           payload});
    if (isLoad)
      dynLoadExpectStage[payload] = dest.getOffset();
  });

  DenseMap<Operation *, std::pair<LoopScheduleIfOp, LoopScheduleIfOp>>
      predicatedPayloads;
  inlineLaunchExpectPairs(pipOp, &predicatedPayloads);
  for (ExpectInfo &ei : expectInfos) {
    auto it = predicatedPayloads.find(ei.payload);
    if (it == predicatedPayloads.end())
      continue;
    ei.issuePredicate = it->second.first.getCond();
    if (it->second.second)
      ei.destPredicate = it->second.second.getCond();
  }

  auto *ctx = builder.getContext();

  SmallVector<LoopScheduleAtOp> stages;
  for (auto &op : pipOp.getStagesBlock().getOperations())
    if (auto stageOp = dyn_cast<LoopScheduleAtOp>(&op))
      stages.push_back(stageOp);

  if (stages.empty())
    return pipOp.emitError("pipeline has no stages");

  auto terminatorOp =
      cast<LoopScheduleTerminatorOp>(pipOp.getStagesBlock().getTerminator());

  OpBuilder hwBuilder(ctx);
  hwBuilder.setInsertionPointToEnd(hwBody);

  Value falseConst =
      hw::ConstantOp::create(hwBuilder, loc, hwBuilder.getI1Type(), 0);
  Value trueConst =
      hw::ConstantOp::create(hwBuilder, loc, hwBuilder.getI1Type(), 1);

  BackedgeBuilder bb(hwBuilder, loc);

  unsigned numIterArgs = pipOp.getInits().size();
  SmallVector<Backedge> iterArgBackedges;
  for (unsigned i = 0; i < numIterArgs; ++i) {
    Value init = mapping.lookup(pipOp.getInits()[i]);
    iterArgBackedges.push_back(bb.get(init.getType()));
  }

  for (auto [arg, be] :
       llvm::zip(pipOp.getStagesBlock().getArguments(), iterArgBackedges))
    mapping.map(arg, Value(be));

  // The loop condition is produced by some stage — SCFToLoopSchedule's
  // late-condition guard guarantees its cycle is within the first initiation
  // interval. Stand it up as a backedge here so the active/CE chain can be
  // built first; resolve it after lowering the producing stage below.
  Backedge condValueBE = bb.get(hwBuilder.getI1Type());
  Value condValue = Value(condValueBE);

  // Determine which stage produces the condition.
  Value condTermVal = terminatorOp.getCondition();
  unsigned condStageIdx = 0;
  for (auto [idx, s] : llvm::enumerate(stages)) {
    if (condTermVal.getDefiningOp() == s.getOperation()) {
      condStageIdx = idx;
      break;
    }
  }

  // A condition produced by a later stage (condStageIdx > 0) is decided one
  // or more cycles AFTER the iteration it belongs to entered the pipeline,
  // so it cannot gate that iteration's own launch — and while no live
  // iteration occupies the condition stage the condition cone is reading
  // idle stage registers, i.e. garbage. Launches are therefore gated on
  // "no live iteration has a decided-false condition":
  //
  //     condEffective = !stageCE[condStageIdx] | condValue
  //
  // While the condition stage is unoccupied (pipeline fill, and the very
  // first iteration) the pipeline keeps launching; those launches are
  // speculative, and the one launched past the loop's first decided-false
  // (the "ghost") has its effects squashed by the kill chain built after
  // the stage-CE chain below. The scheduler guarantees at most one ghost by
  // requiring the condition's start cycle <= II, and guarantees the squash
  // is sufficient by requiring every observable effect to be scheduled at
  // or after the condition's cycle (SCFToLoopSchedule's late-condition
  // guard). A backedge because stageCE[condStageIdx] does not exist yet.
  std::optional<Backedge> condEffectiveBE;
  Value condEffective = condValue;
  if (condStageIdx > 0) {
    condEffectiveBE = bb.get(hwBuilder.getI1Type());
    condEffective = Value(*condEffectiveBE);
  }

  // Phase 3B: stall is a backedge resolved at the end once `memPorts`
  // are fully populated and per-expect `done` signals are looked up.
  // Gating below wires `notStall` into the pipeline's state registers
  // (active, II counter, stageCE shift chain) as well as the stage-CE
  // consumption for rd_en/wr_en gates, so a low `done` at destStage
  // freezes the whole pipeline without dropping in-flight requests.
  Backedge stallBE = bb.get(hwBuilder.getI1Type());
  Value stall = Value(stallBE);
  Value notStall = comb::createOrFoldNot(hwBuilder, loc, stall);

  Backedge activeNextBE = bb.get(hwBuilder.getI1Type());
  auto activeReg = seq::CompRegClockEnabledOp::create(
      hwBuilder, loc, Value(activeNextBE), clk, notStall, rst, falseConst,
      hwBuilder.getStringAttr(namePrefix + "_active"));
  Value active = activeReg;

  Value holdActive =
      comb::AndOp::create(hwBuilder, loc, active, condEffective);
  Value activeNext =
      comb::OrOp::create(hwBuilder, loc, startSignal, holdActive);
  activeNextBE.setValue(activeNext);

  uint64_t II = pipOp.getII();
  // The issue gate: `active` historically, or `active | child_start` when
  // this pipeline PRE-ARMS (its iter-arg registers already hold their
  // inits from the previous invocation's drain edge, so stage 0 may
  // issue in the launch cycle itself). Whether pre-arm applies is only
  // known at the iter-arg preload loop below — the feedback registers
  // must exist to analyze — so the gate is a backedge resolved there.
  // When pre-arm is declined the backedge resolves to the plain `active`
  // Value and the emitted IR is byte-identical to the historical form.
  //
  // Issuing in the launch cycle cannot race the pipeline's own stall:
  // every stall term is stage-occupancy-gated (`stageCE[dest] & ~valid`
  // for expects, raw stage gate & ~ready for posted stores), and during
  // the done-held idle window and the launch cycle all stage CEs are 0,
  // so stall is 0 by construction. The loop-module path additionally
  // gates `startSignal` on the parent's stall (the pend latch), so a
  // parent-stalled launch cannot issue either.
  std::optional<Backedge> issueGateBE;
  Value issueGate = active;
  if (allowPreArm) {
    assert(preArmIssue && "pre-arm requires the machine's registered arm");
    issueGateBE = bb.get(hwBuilder.getI1Type());
    issueGate = Value(*issueGateBE);
  }
  Value ceGen;
  if (II == 1) {
    ceGen = issueGate;
  } else {
    unsigned counterWidth = llvm::Log2_64_Ceil(II);
    Type counterType = IntegerType::get(ctx, counterWidth);
    Value cZero = hw::ConstantOp::create(hwBuilder, loc, counterType, 0);
    Value cOne = hw::ConstantOp::create(hwBuilder, loc, counterType, 1);
    Value cIIMinusOne =
        hw::ConstantOp::create(hwBuilder, loc, counterType, II - 1);

    Backedge counterBackedge = bb.get(counterType);
    auto counterReg = seq::CompRegClockEnabledOp::create(
        hwBuilder, loc, Value(counterBackedge), clk, notStall, rst, cZero,
        hwBuilder.getStringAttr(namePrefix + "_ii_counter"));

    Value counterPlusOne =
        comb::AddOp::create(hwBuilder, loc, counterReg, cOne);
    Value atMax = comb::ICmpOp::create(
        hwBuilder, loc, comb::ICmpPredicate::eq, counterReg, cIIMinusOne);
    Value wrapped =
        comb::MuxOp::create(hwBuilder, loc, atMax, cZero, counterPlusOne);
    // The issue gate (not bare `active`) seeds the counter so a
    // launch-cycle issue starts the II cadence at the launch: counter 1
    // the cycle after the first issue, wrapping to the next issue at
    // T + II.
    Value counterNext =
        comb::MuxOp::create(hwBuilder, loc, issueGate, wrapped, cZero);
    counterBackedge.setValue(counterNext);

    Value isZero = comb::ICmpOp::create(
        hwBuilder, loc, comb::ICmpPredicate::eq, counterReg, cZero);
    ceGen = comb::AndOp::create(hwBuilder, loc, isZero, issueGate);
  }

  Value activeCE = comb::AndOp::create(hwBuilder, loc, ceGen, condEffective);

  // Raw stage-CE shift chain (unstalled): each register holds during stall
  // (CE=notStall) so positional iteration info isn't lost.
  SmallVector<Value> stageCE(stages.size());
  stageCE[0] = activeCE;
  for (unsigned i = 1; i < stages.size(); ++i) {
    auto ceName = hwBuilder.getStringAttr(
        (namePrefix + "_ce_stage_" + std::to_string(i)).str());
    stageCE[i] = seq::CompRegClockEnabledOp::create(
        hwBuilder, loc, stageCE[i - 1], clk, notStall, rst, falseConst,
        ceName);
  }
  // Gated stage-CE used for memory-side enables (rd_en / wr_en) and any
  // other consumer that must go low during stall — without this the
  // memory would see stuck-high enables for the cycles the pipeline
  // idles, creating spurious repeats.
  SmallVector<Value> gatedStageCE(stages.size());
  for (unsigned i = 0; i < stages.size(); ++i)
    gatedStageCE[i] =
        comb::AndOp::create(hwBuilder, loc, stageCE[i], notStall);

  // Late-condition kill chain. killAt is the condition of the iteration
  // CURRENTLY at each stage >= condStageIdx: condValue itself at the
  // condition stage (the unregistered cone — decided in that same cycle),
  // then registered forward in lockstep with the stage-CE shift chain.
  // `effectGate[s]` replaces gatedStageCE[s] as the enable for everything
  // observable a stage does (memory rd_en/wr_en, compute-op share gates):
  // for a valid iteration its kill bit carries its own true condition and
  // changes nothing; for the ghost launched past the loop's first
  // decided-false it is that false condition, so the ghost's effects are
  // squashed at the condition stage combinationally and at every later
  // stage through the registered copy travelling beside it. Stages before
  // the condition stage cannot be gated (the condition is not decided
  // yet) — the scheduler refuses pipelines with observable effects there.
  // condEffective resolves here: launches are gated by a decided-false
  // only, never by the idle cone (pipeline fill reads garbage stage regs).
  SmallVector<Value> effectGate(gatedStageCE.begin(), gatedStageCE.end());
  // The kill bit beside each stage's iteration (null: nothing to kill).
  SmallVector<Value> killAtStage(stages.size());
  if (condStageIdx > 0) {
    Value condStageOccupied = stageCE[condStageIdx];
    Value notOccupied =
        comb::createOrFoldNot(hwBuilder, loc, condStageOccupied);
    condEffectiveBE->setValue(
        comb::OrOp::create(hwBuilder, loc, notOccupied, condValue));
    // Refresh the local handle: setValue RAUWs existing uses, but Values
    // taken from the backedge BEFORE resolution still point at the orphaned
    // placeholder (see the condValue refresh in the stage loop below).
    condEffective = Value(*condEffectiveBE);
    Value killAt = condValue;
    effectGate[condStageIdx] =
        comb::AndOp::create(hwBuilder, loc, gatedStageCE[condStageIdx],
                            killAt);
    killAtStage[condStageIdx] = killAt;
    for (unsigned s = condStageIdx + 1; s < stages.size(); ++s) {
      killAt = seq::CompRegClockEnabledOp::create(
          hwBuilder, loc, killAt, clk, notStall, rst, falseConst,
          hwBuilder.getStringAttr(
              (namePrefix + "_kill_s" + std::to_string(s)).str()));
      effectGate[s] =
          comb::AndOp::create(hwBuilder, loc, gatedStageCE[s], killAt);
      killAtStage[s] = killAt;
    }
  }

  // Per-expect completion tracking. The memory emits an honest 1-cycle
  // pulse on `done` per request, with read data valid ON the pulse (the
  // on-chip done chain matches the data latency; the AXI adapter delays
  // done to its registered rd_data). With the expect planted `latency`
  // stages after the issue, several iterations' requests are in flight
  // on one port at once, so a single sticky bit cannot attribute dones
  // to iterations. Instead each expect owns a small counter plus — for
  // loads — a data FIFO sized to the issue→dest stage distance:
  //   * every done pulse increments the counter and pushes the live
  //     rdData;
  //   * the consume cycle (stageCE[dest] & !stall) pops;
  //   * the expect's stage stalls only while the counter is empty AND
  //     no done is arriving this cycle, so on-time dones (on-chip
  //     single-consumer ports) pass through with zero overhead via the
  //     combinational empty-FIFO bypass.
  // Attribution is positional: a port serves requests in issue order,
  // so the k-th done belongs to the k-th unconsumed iteration. When
  // several expects share one port we must additionally know WHICH expect
  // issued the k-th request; see the issue-window analysis below (a
  // rotation for a window narrower than II, an issue-order tag FIFO
  // otherwise). A PREDICATED pair (a load under an `if`) issues only where
  // its launch's condition holds, so a rotation, which assumes one request
  // per expect per iteration, cannot attribute its port's dones: a group
  // with one takes the tag FIFO, pushed on the predicated issue, and the
  // expect consumes and stalls only where its condition, carried to its
  // stage, holds.
  //
  // Posted (no_wait) accesses on ports with acceptance backpressure: each
  // entry is (un-stall-gated issue gate, port ready). The Phase 3B stall
  // ORs in `rawGate & !ready` so a posted request is never dropped by a
  // busy memory; the enable itself is gated `& ready` at the issue site.
  SmallVector<std::pair<Value, Value>> postedReadyStalls;
  unsigned numSlowReads = 0;
  Value stalled;
  // Whether there is anything to wait for.
  bool mayStall = !expectInfos.empty();
  pipOp.walk([&](Operation *op) {
    Value memory;
    if (auto load = dyn_cast<HWLoadLoweringInterface>(op))
      memory = load.getMemoryValue();
    else if (auto store = dyn_cast<HWStoreLoweringInterface>(op))
      memory = store.getMemoryValue();
    auto it = memory ? memPorts.find(memory) : memPorts.end();
    mayStall |= isSeqDynAccess(op) || (it != memPorts.end() && it->second.ready);
  });
  // Per-expect combinational "may consume this cycle" levels, indexed
  // like expectInfos; null when the expect has no done to wait on.
  SmallVector<Value> expectValid(expectInfos.size());
  // The predicated pairs' conditions as their issue and expect stages see
  // them, indexed like expectInfos (null where unpredicated): values of
  // those stages, so resolved once the stages are lowered.
  SmallVector<Value> issuePred(expectInfos.size());
  SmallVector<Value> destPred(expectInfos.size());
  struct PendingPredicate {
    Backedge hw;
    Value value;
    unsigned stage;
    Value *slot; // its issuePred / destPred entry, which uses after resolve
  };
  SmallVector<PendingPredicate> pendingPredicates;
  for (auto [eIdx, ei] : llvm::enumerate(expectInfos)) {
    if (ei.issuePredicate) {
      Backedge be = bb.get(hwBuilder.getI1Type());
      issuePred[eIdx] = be;
      pendingPredicates.push_back(
          {be, ei.issuePredicate, ei.issueStageOffset, &issuePred[eIdx]});
    }
    if (ei.destPredicate) {
      Backedge be = bb.get(hwBuilder.getI1Type());
      destPred[eIdx] = be;
      pendingPredicates.push_back(
          {be, ei.destPredicate, ei.destStageOffset, &destPred[eIdx]});
    }
  }
  // Load-data splices to apply to the issue stage's per-stage port copy
  // once `perStagePorts` is initialized below.
  struct DataSplice {
    unsigned issueStage;
    Value portValue;
    Value data;
  };
  SmallVector<DataSplice> dataSplices;
  // Group expects by (port, done stream) for done distribution. Ports with
  // a split write-done (read+write dyn faces, e.g. an rw AXI port) put load
  // expects on the read `done` and store expects on `wrDone`: each
  // direction completes in issue order WITHIN itself, but cross-direction
  // interleaving (pipeline fill issues several loads before the first
  // store's stage is reached) would break a shared positional rotation.
  llvm::MapVector<std::pair<Value, unsigned>, SmallVector<unsigned>>
      portExpects;
  for (auto [eIdx, ei] : llvm::enumerate(expectInfos)) {
    auto it = memPorts.find(ei.portValue);
    if (it == memPorts.end() || !it->second.done)
      continue;
    if (ei.destStageOffset >= stages.size())
      continue;
    unsigned wrStream = (!ei.isLoad && it->second.wrDone) ? 1 : 0;
    portExpects[{ei.portValue, wrStream}].push_back(eIdx);
  }
  for (auto &[groupKey, eIdxs] : portExpects) {
    Value portValue = groupKey.first;
    auto &groupPort = memPorts.find(portValue)->second;
    Value done = groupKey.second ? groupPort.wrDone : groupPort.done;
    llvm::stable_sort(eIdxs, [&](unsigned a, unsigned b) {
      return expectInfos[a].issueStageOffset <
             expectInfos[b].issueStageOffset;
    });
    // Done distribution for ports shared by several expects.
    //
    // THE INVARIANT: responses on a single-ID port come back in REQUEST
    // ISSUE ORDER, so the k-th done belongs to the k-th request the port
    // accepted. What needs deciding is which expect issued that request.
    //
    // Expect r issues in cycle o_r + II*i (o_r = its issue at-offset, i =
    // the iteration), and a stall freezes every stage together, so the
    // order in which the port sees requests is the static sort of
    // {o_r + II*i}. That sequence is the plain cyclic rotation
    // o_0, o_1, ..., o_{k-1}, o_0, ... exactly when the expects' whole
    // ISSUE WINDOW fits inside one II:
    //
    //     max(o_r) - min(o_r) < II
    //
    // i.e. every iteration's requests are all issued before the next
    // iteration's first one. That is the vadd/saxpy shape on a shared
    // bundle — two INDEPENDENT reads, which the modulo scheduler packs
    // into ADJACENT at-offsets (window 1, II 2) — and there the rotation
    // is exact, prologue and epilogue included (iteration 0 issues all k
    // in order; the last iteration likewise), so keep it: it is one
    // log2(k)-bit register.
    //
    // A DEPENDENT pair does not fit. `x[colidx[j]]`'s address IS
    // `colidx[j]`'s data, so the scheduler cannot issue it until that
    // read's expect — a whole `--axi-port-latency` window downstream,
    // plus a cycle of address arithmetic — while II stays at 2 because
    // the port still only accepts one request per cycle. The window is 17
    // wide, so the port carries floor(window/II) requests from the
    // earlier expect before the later expect's first one and a rotation
    // is off by that many for the rest of the run: every response lands
    // in the wrong expect's FIFO and the loop reads plausible garbage.
    //
    // For a window that wide, CARRY THE TAG instead of assuming it: a
    // FIFO of expect ranks, pushed on each expect's issue pulse, popped
    // by each done. Its head names the expect the arriving done belongs
    // to — in true issue order, through prologue, epilogue and stalls
    // alike. `gatedStageCE[o_r]` is exactly that issue pulse: a dynamic
    // access's enable is `gatedStageCE & ready` and Phase 3B stalls on
    // `stageCE[o_r] & !ready`, so gatedStageCE[o_r] high implies ready
    // high and the two coincide cycle for cycle. The head is a plain
    // register with no bypass, which is sound because a done never
    // arrives in the same cycle as the request it answers (the expect
    // sits at least one stage past its launch) — and it keeps the tag out
    // of the `notStall` cone.
    SmallVector<Value> doneFor(eIdxs.size(), done);
    if (eIdxs.size() > 1) {
      unsigned issueWindow = expectInfos[eIdxs.back()].issueStageOffset -
                             expectInfos[eIdxs.front()].issueStageOffset;
      bool predicated = llvm::any_of(
          eIdxs, [&](unsigned e) { return bool(issuePred[e]); });
      if (issueWindow < II && !predicated) {
        unsigned k = eIdxs.size();
        auto rrTy = IntegerType::get(ctx, llvm::Log2_64_Ceil(k));
        Value rrZero = hw::ConstantOp::create(hwBuilder, loc, rrTy, 0);
        Value rrLast = hw::ConstantOp::create(hwBuilder, loc, rrTy, k - 1);
        Value rrOne = hw::ConstantOp::create(hwBuilder, loc, rrTy, 1);
        Backedge rrBE = bb.get(rrTy);
        Value rr = Value(rrBE);
        Value atLast = comb::ICmpOp::create(
            hwBuilder, loc, comb::ICmpPredicate::eq, rr, rrLast);
        Value rrInc = comb::MuxOp::create(
            hwBuilder, loc, atLast, rrZero,
            comb::AddOp::create(hwBuilder, loc, rr, rrOne, false));
        Value rrHeld = comb::MuxOp::create(hwBuilder, loc, done, rrInc, rr);
        Value rrNext =
            comb::MuxOp::create(hwBuilder, loc, startSignal, rrZero, rrHeld);
        auto rrName = hwBuilder.getStringAttr(
            (namePrefix + "_done_rr_" + std::to_string(eIdxs.front())).str());
        Value rrReg = seq::CompRegOp::create(hwBuilder, loc, rrNext, clk, rst,
                                             rrZero, rrName);
        rrBE.setValue(rrReg);
        for (unsigned rank = 0; rank < k; ++rank) {
          Value isMine = comb::ICmpOp::create(
              hwBuilder, loc, comb::ICmpPredicate::eq, rrReg,
              hw::ConstantOp::create(hwBuilder, loc, rrTy, rank));
          doneFor[rank] = comb::AndOp::create(hwBuilder, loc, done, isMine);
        }
      } else {
        unsigned k = eIdxs.size();
        if (llvm::any_of(eIdxs, [&](unsigned e) {
              return expectInfos[e].issueStageOffset >= stages.size();
            }))
          return pipOp.emitError(
              "dynamic access issues outside the pipeline's stage list");
        auto tagTy = IntegerType::get(ctx, llvm::Log2_64_Ceil(k));
        // Depth. Expect r can hold at most floor((dest_r - o_r)/II) + 1
        // requests issued-but-not-done: its dest stage stalls the WHOLE
        // pipeline (freezing every issue) until its done has arrived, so
        // no iteration passes dest_r with its request outstanding, and
        // the iterations in flight between o_r and dest_r are that many.
        // Summing over the group bounds the FIFO exactly, so it can
        // never overflow and the push needs no full-check.
        unsigned tagDepth = 0;
        for (unsigned eIdx : eIdxs) {
          auto &ei = expectInfos[eIdx];
          unsigned reach = ei.destStageOffset > ei.issueStageOffset
                               ? ei.destStageOffset - ei.issueStageOffset
                               : 1;
          tagDepth += reach / std::max<uint64_t>(1, II) + 1;
        }
        auto tcTy = IntegerType::get(
            ctx, std::max(1u, llvm::Log2_64_Ceil(tagDepth + 1)));
        Value tagZero = hw::ConstantOp::create(hwBuilder, loc, tagTy, 0);
        Value tcZero = hw::ConstantOp::create(hwBuilder, loc, tcTy, 0);
        Value tcOne = hw::ConstantOp::create(hwBuilder, loc, tcTy, 1);
        Backedge tcBE = bb.get(tcTy);
        Value tcount = Value(tcBE);
        Value tagEmpty = comb::ICmpOp::create(
            hwBuilder, loc, comb::ICmpPredicate::eq, tcount, tcZero);
        Value tagNotEmpty = comb::createOrFoldNot(hwBuilder, loc, tagEmpty);
        // At most one rank pushes per cycle: two accesses to one port in
        // the same mod-II class are rejected outright below ("accessing
        // the same memory on the same cycle"), and stages fire one cycle
        // apart otherwise. The reverse walk still makes the choice
        // deterministic (lowest rank wins) rather than undefined.
        Value tagPush = falseConst;
        Value tagIn = tagZero;
        for (unsigned rank = k; rank-- > 0;) {
          Value issue =
              gatedStageCE[expectInfos[eIdxs[rank]].issueStageOffset];
          if (Value pred = issuePred[eIdxs[rank]])
            issue = comb::AndOp::create(hwBuilder, loc, issue, pred, false);
          tagPush = comb::OrOp::create(hwBuilder, loc, tagPush, issue, false);
          tagIn = comb::MuxOp::create(
              hwBuilder, loc, issue,
              hw::ConstantOp::create(hwBuilder, loc, tagTy, rank), tagIn);
        }
        Value tagPop =
            comb::AndOp::create(hwBuilder, loc, done, tagNotEmpty, false);
        Value tcInc =
            comb::MuxOp::create(hwBuilder, loc, tagPush, tcOne, tcZero);
        Value tcDec =
            comb::MuxOp::create(hwBuilder, loc, tagPop, tcOne, tcZero);
        Value tcHeld = comb::SubOp::create(
            hwBuilder, loc,
            comb::AddOp::create(hwBuilder, loc, tcount, tcInc, false), tcDec,
            false);
        Value tcNext =
            comb::MuxOp::create(hwBuilder, loc, startSignal, tcZero, tcHeld);
        Value tcReg = seq::CompRegOp::create(
            hwBuilder, loc, tcNext, clk, rst, tcZero,
            hwBuilder.getStringAttr((namePrefix + "_done_tag_count_" +
                                     std::to_string(eIdxs.front()))
                                        .str()));
        tcBE.setValue(tcReg);
        // Shift-register FIFO, head at entry[0] — the same shape as the
        // per-expect data FIFO below. A pop consumes the head first, so a
        // simultaneous push lands at count-1; otherwise at count.
        SmallVector<Value> tagEntries;
        SmallVector<Backedge> tagBEs;
        for (unsigned i = 0; i < tagDepth; ++i) {
          tagBEs.push_back(bb.get(tagTy));
          tagEntries.push_back(seq::CompRegOp::create(
              hwBuilder, loc, Value(tagBEs.back()), clk, rst, tagZero,
              hwBuilder.getStringAttr(
                  (namePrefix + "_done_tag_" + std::to_string(eIdxs.front()) +
                   "_" + std::to_string(i))
                      .str())));
        }
        Value tagWrIdx = comb::MuxOp::create(
            hwBuilder, loc, tagPop,
            comb::SubOp::create(hwBuilder, loc, tcReg, tcOne, false), tcReg);
        for (unsigned i = 0; i < tagDepth; ++i) {
          Value upper = (i + 1 < tagDepth) ? tagEntries[i + 1] : tagZero;
          Value shifted =
              comb::MuxOp::create(hwBuilder, loc, tagPop, upper, tagEntries[i]);
          Value wsel = comb::ICmpOp::create(
              hwBuilder, loc, comb::ICmpPredicate::eq, tagWrIdx,
              hw::ConstantOp::create(hwBuilder, loc, tcTy, i));
          Value writeI =
              comb::AndOp::create(hwBuilder, loc, tagPush, wsel, false);
          tagBEs[i].setValue(
              comb::MuxOp::create(hwBuilder, loc, writeI, tagIn, shifted));
        }
        // An empty FIFO means the done answers a request this group never
        // issued (a posted access with no expect on the same done
        // stream). Give it to nobody: the waiting expect then stalls,
        // which is a hang rather than a silent mis-attribution.
        for (unsigned rank = 0; rank < k; ++rank) {
          Value isMine = comb::ICmpOp::create(
              hwBuilder, loc, comb::ICmpPredicate::eq, tagEntries[0],
              hw::ConstantOp::create(hwBuilder, loc, tagTy, rank));
          doneFor[rank] = comb::AndOp::create(
              hwBuilder, loc, done,
              comb::AndOp::create(hwBuilder, loc, tagNotEmpty, isMine, false),
              false);
        }
      }
    }
    for (auto [rank, eIdx] : llvm::enumerate(eIdxs)) {
      auto &ei = expectInfos[eIdx];
      Value doneE = doneFor[rank];
      // Responses waiting for their consume belong to iterations past the
      // issue stage and not past the dest stage, and the pipeline's live
      // iterations sit II stages apart (a stall freezes them together):
      // at most ceil((dest - issue) / II), bounding both the counter and
      // the data FIFO.
      unsigned reach = ei.destStageOffset > ei.issueStageOffset
                           ? ei.destStageOffset - ei.issueStageOffset
                           : 1;
      unsigned depth = llvm::divideCeil(reach, std::max<uint64_t>(1, II));
      auto cntTy =
          IntegerType::get(ctx, std::max(1u, llvm::Log2_64_Ceil(depth + 1)));
      Value cntZero = hw::ConstantOp::create(hwBuilder, loc, cntTy, 0);
      Value cntOne = hw::ConstantOp::create(hwBuilder, loc, cntTy, 1);
      Value cntMax = hw::ConstantOp::create(hwBuilder, loc, cntTy, depth);
      Backedge cntBE = bb.get(cntTy);
      Value count = Value(cntBE);
      // Empty is a register of its own (`count == 0`, from the next count):
      // it selects the consumer's data between the live response and the
      // head, so it comes straight from a flop rather than through a
      // compare on the counter, whose fanout keeps synthesis from retiming
      // the compare into it (gemm's multiply-add operand).
      Backedge emptyBE = bb.get(hwBuilder.getI1Type());
      Value isEmpty = Value(emptyBE);
      Value notEmpty = comb::createOrFoldNot(hwBuilder, loc, isEmpty);
      Value consumeEff = comb::AndOp::create(
          hwBuilder, loc, stageCE[ei.destStageOffset], notStall, false);
      if (Value pred = destPred[eIdx])
        consumeEff = comb::AndOp::create(hwBuilder, loc, consumeEff, pred,
                                         false);
      // A done arriving on the consume cycle of an empty FIFO is consumed
      // live (bypass): no push, zero stall overhead for on-time dones.
      Value bypass =
          comb::AndOp::create(hwBuilder, loc, consumeEff, isEmpty, false);
      Value pop =
          comb::AndOp::create(hwBuilder, loc, consumeEff, notEmpty, false);
      Value isFull = comb::ICmpOp::create(
          hwBuilder, loc, comb::ICmpPredicate::eq, count, cntMax);
      Value push = comb::AndOp::create(
          hwBuilder, loc, doneE,
          comb::AndOp::create(hwBuilder, loc,
                              comb::createOrFoldNot(hwBuilder, loc, bypass),
                              comb::createOrFoldNot(hwBuilder, loc, isFull),
                              false),
          false);
      Value inc = comb::MuxOp::create(hwBuilder, loc, push, cntOne, cntZero);
      Value dec = comb::MuxOp::create(hwBuilder, loc, pop, cntOne, cntZero);
      Value cntHeld = comb::SubOp::create(
          hwBuilder, loc,
          comb::AddOp::create(hwBuilder, loc, count, inc, false), dec, false);
      Value cntNext =
          comb::MuxOp::create(hwBuilder, loc, startSignal, cntZero, cntHeld);
      auto cntName = hwBuilder.getStringAttr(
          (namePrefix + "_expect_count_" + std::to_string(eIdx)).str());
      Value cntReg = seq::CompRegOp::create(hwBuilder, loc, cntNext, clk, rst,
                                            cntZero, cntName);
      cntBE.setValue(cntReg);
      Value trueBit = hw::ConstantOp::create(hwBuilder, loc,
                                             hwBuilder.getI1Type(), 1);
      Value emptyReg = seq::CompRegOp::create(
          hwBuilder, loc,
          comb::ICmpOp::create(hwBuilder, loc, comb::ICmpPredicate::eq,
                               cntNext, cntZero),
          clk, rst, trueBit,
          hwBuilder.getStringAttr(
              (namePrefix + "_expect_empty_" + std::to_string(eIdx)).str()));
      emptyBE.setValue(emptyReg);
      // Setting the backedge rewrote the uses so far; the FIFO below reads
      // the register itself.
      isEmpty = emptyReg;
      expectValid[eIdx] =
          comb::OrOp::create(hwBuilder, loc, doneE, notEmpty, false);

      // Load-data FIFO: push the live rdData on each done pulse, pop on
      // consume; the consumer reads the head (or the live wire through
      // the empty bypass). The oldest response is in a head register, so
      // the consumer reads a flop; the rest are in the body, read at its
      // oldest entry, `count - 2`, when the head pops. The body is a shift
      // register per data bit, an `!hw.array<n x i1>` with one enable and
      // no reset, shifted in at index 0 and read at an index: the form
      // synthesis maps to an SRL read at its address (one LUT a bit for up
      // to 32 entries). A register per entry, or a word-wide array, it keeps
      // in flops and a read mux (gemver's four 23-entry FIFOs: 3,328 flops
      // and ~950 LUTs).
      Value liveRdData =
          ei.isLoad ? memPorts.find(portValue)->second.rdData : Value();
      if (!liveRdData)
        continue;
      // With at most one response waiting, the next request is taken no
      // earlier than this one's data is consumed, and a memory that holds it
      // until then is all it takes.
      if (depth == 1 && eIdxs.size() == 1 &&
          memPorts.find(portValue)->second.holdsRdData)
        continue;
      std::string fifoName =
          (namePrefix + "_expect_fifo_" + std::to_string(eIdx)).str();
      Value holdsOne = comb::ICmpOp::create(
          hwBuilder, loc, comb::ICmpPredicate::eq, cntReg, cntOne);
      Value popsLast =
          comb::AndOp::create(hwBuilder, loc, pop, holdsOne, false);
      // Two or more held: a pop moves the body's oldest into the head.
      Value fromBody = comb::createOrFoldNot(
          hwBuilder, loc,
          comb::OrOp::create(hwBuilder, loc, isEmpty, holdsOne));
      Value bodyOldest;
      if (depth > 1) {
        // A response goes to the body unless the head takes it: when the
        // FIFO is empty, or it pops its only entry as this one arrives.
        Value bodyPush = comb::AndOp::create(
            hwBuilder, loc, push,
            comb::createOrFoldNot(
                hwBuilder, loc,
                comb::OrOp::create(hwBuilder, loc, isEmpty, popsLast)),
            false);
        unsigned entries = depth - 1;
        if (entries == 1) {
          bodyOldest = seq::CompRegClockEnabledOp::create(
              hwBuilder, loc, liveRdData, clk, bodyPush,
              hwBuilder.getStringAttr(fifoName + "_0"));
        } else {
          auto i1 = hwBuilder.getI1Type();
          auto idxTy = IntegerType::get(ctx, llvm::Log2_64_Ceil(entries));
          Value idx = comb::ExtractOp::create(
              hwBuilder, loc, idxTy,
              comb::SubOp::create(hwBuilder, loc, cntReg,
                                  hw::ConstantOp::create(hwBuilder, loc,
                                                         cntTy, 2),
                                  false),
              0);
          Value zeroIdx = hw::ConstantOp::create(hwBuilder, loc, idxTy, 0);
          auto bitsTy = hw::ArrayType::get(i1, entries);
          auto lowTy = hw::ArrayType::get(i1, entries - 1);
          unsigned width = hw::getBitWidth(liveRdData.getType());
          SmallVector<Value> oldest; // the highest bit first, for concat
          for (unsigned b = width; b-- > 0;) {
            Value bit = comb::ExtractOp::create(hwBuilder, loc, i1,
                                                liveRdData, b);
            Backedge self = bb.get(bitsTy);
            // {sr[entries-2:0], bit}: array_concat's first operand is the
            // high part, so the new bit lands at index 0.
            Value next = hw::ArrayConcatOp::create(
                hwBuilder, loc,
                ValueRange{hw::ArraySliceOp::create(hwBuilder, loc, lowTy,
                                                    self, zeroIdx),
                           hw::ArrayCreateOp::create(hwBuilder, loc,
                                                     ValueRange{bit})});
            Value reg = seq::CompRegClockEnabledOp::create(
                hwBuilder, loc, next, clk, bodyPush,
                hwBuilder.getStringAttr(fifoName + "_bit" +
                                        std::to_string(b)));
            self.setValue(reg);
            oldest.push_back(hw::ArrayGetOp::create(hwBuilder, loc, reg, idx));
          }
          bodyOldest = comb::ConcatOp::create(hwBuilder, loc, oldest);
        }
      }
      // The head takes the arriving response when the FIFO is empty or
      // pops its only entry, and the body's oldest on any other pop.
      Value headLoad = comb::AndOp::create(
          hwBuilder, loc, push,
          comb::OrOp::create(hwBuilder, loc, isEmpty, popsLast), false);
      Value headIn = liveRdData;
      if (bodyOldest) {
        headLoad = comb::OrOp::create(
            hwBuilder, loc, headLoad,
            comb::AndOp::create(hwBuilder, loc, pop, fromBody, false), false);
        headIn = comb::MuxOp::create(hwBuilder, loc, fromBody, bodyOldest,
                                     liveRdData);
      }
      Value head = seq::CompRegClockEnabledOp::create(
          hwBuilder, loc, headIn, clk, headLoad,
          hwBuilder.getStringAttr(fifoName + "_head"));
      Value outData =
          comb::MuxOp::create(hwBuilder, loc, isEmpty, liveRdData, head);
      dataSplices.push_back({ei.issueStageOffset, portValue, outData});
    }
  }

  // Per-stage memory port mappings. Loads/stores in stage `i` accumulate in
  // `perStagePorts[i]` so that multiple accesses to the same memref across
  // stages don't clobber each other in a single shared MemPortMapping. After
  // all stages are lowered we mux them together into `memPorts` using the
  // stage clock-enables as selectors.
  SmallVector<DenseMap<Value, MemPortMapping>> perStagePorts(stages.size());
  for (unsigned s = 0; s < stages.size(); ++s)
    for (auto &entry : memPorts)
      perStagePorts[s][entry.first].rdData = entry.second.rdData;
  // Route each expect's FIFO output (head / live bypass) to the load that
  // issued it: handleHWLoad maps the load's result from the issue stage's
  // per-stage rdData slot.
  for (auto &ds : dataSplices)
    if (ds.issueStage < stages.size())
      perStagePorts[ds.issueStage][ds.portValue].rdData = ds.data;

  // Delay chains for cross-stage values. If a value V is produced at stage J
  // and consumed at stage K > J+1, we must insert (K - J - 1) delay registers
  // so the consumer sees the correct pipeline iteration rather than whatever
  // value currently occupies stage J's register (which is overwritten each
  // cycle in an II=1 pipeline). chain[0] is the direct stage J register;
  // chain[k] (k >= 1) is a delay register clocked on stageCE[J + k]. Consumer
  // stage K reads chain[K - J - 1].
  // Cross-stage delay registers. Owns a per-value delay chain so that
  // when stage J yields a value consumed at stage K > J + L + 1 (with L
  // = the producing op's cycle latency), the consumer reads from an
  // appropriately-clocked shift register rather than the constantly-
  // overwriting stage-J register. The chain MUST clock on the
  // stall-gated CE: the stage value registers freeze during a stall, and
  // a raw-CE chain would keep shifting, sliding values across iterations
  // (each consumer would read a LATER iteration's value — caught by the
  // axi_copy end-to-end test as dst[i] = src[i+1]).
  //
  // At II > 1 the registers of the stages in phase p of the II shift in
  // the cycles of that phase: when some iteration is in one of those
  // stages. Every live iteration is in a stage of the phase the cycle is
  // in (they issue II cycles apart), so this is each phase-p cycle from the
  // first issue to the last drain, and nothing else. Stage 0 counts from
  // the issue slot, before the loop condition admits the iteration: a
  // refused one only rewrites registers at the time the next would.
  SmallVector<Value> shiftEnables;
  if (II == 1) {
    shiftEnables.push_back(notStall);
  } else {
    // (A phase no stage is in, past a pipeline shorter than its II, stays
    // null: nothing is written in it.)
    shiftEnables.resize(II);
    for (unsigned phase = 0; phase < II && phase < stages.size(); ++phase) {
      SmallVector<Value> occupied;
      for (unsigned s = phase; s < stages.size(); s += II)
        occupied.push_back(s == 0 ? ceGen : stageCE[s]);
      Value any = occupied.size() == 1
                      ? occupied.front()
                      : comb::OrOp::create(hwBuilder, loc, occupied, false);
      shiftEnables[phase] =
          comb::AndOp::create(hwBuilder, loc, any, notStall, false);
    }
  }
  CrossStageValueResolver delayResolver(
      hwBuilder, loc, hwBody, clk, rst, stages, gatedStageCE, mapping,
      operatorLibrary, namePrefix.str(), shiftEnables);

  // The stage results read outside the cycle after their stage: the
  // loop's results, after the drain, from the registers of the last live
  // iteration; and each iter-arg's updated value, which the next iteration
  // reads up to II cycles on (and the preload loads with the init).
  DenseSet<Value> holdingStageValues(terminatorOp.getResults().begin(),
                                     terminatorOp.getResults().end());
  for (LoopScheduleIterArgUpdateOp update :
       loopschedule::getIterArgUpdatesInOrder(pipOp))
    if (update)
      holdingStageValues.insert(loopschedule::getIterArgPhaseResult(update));

  // The last stage that reads each stage result, through the stages that
  // pass it on (whose registers fold into its delay line, see below).
  DenseMap<Value, unsigned> lastRead;
  DenseMap<Operation *, unsigned> stageIndex;
  for (auto [idx, stageOp] : llvm::enumerate(stages))
    stageIndex[stageOp] = idx;
  for (unsigned s = stages.size(); s-- > 0;) {
    for (Value result : stages[s].getResults()) {
      unsigned last = s;
      for (OpOperand &use : result.getUses()) {
        Operation *user = use.getOwner();
        auto userStage = user->getParentOfType<LoopScheduleAtOp>();
        auto it = stageIndex.find(userStage);
        if (it == stageIndex.end())
          continue;
        last = std::max(last, it->second);
        if (isa<LoopScheduleYieldOp>(user) &&
            user->getParentOp() == userStage) {
          Value passedOn = userStage.getResult(use.getOperandNumber());
          if (!holdingStageValues.contains(passedOn))
            last = std::max(last, lastRead.lookup(passedOn));
        }
      }
      lastRead[result] = last;
    }
  }

  for (auto [stageIdx, stageOp] : llvm::enumerate(stages)) {
    Block &body = stageOp.getBodyBlock();
    hwBuilder.setInsertionPointToEnd(hwBody);

    // Track load results from local hlmem memories. These skip the stage
    // register because the hlmem's latency=1 read port already provides the
    // 1-cycle delay the scheduler expects.
    DenseSet<Value> localLoadResults;

    for (auto &op : body.getOperations()) {
      if (isa<LoopScheduleYieldOp, LoopScheduleIterArgUpdateOp>(&op))
        continue;

      // Temporarily override the mapping entries for any operands that come
      // from earlier stages so the clone sees the correctly-delayed version,
      // the operands of the ops in an `if` included. Restore the original
      // mappings after lowering this op so later uses aren't affected.
      SmallVector<std::pair<Value, Value>> savedMappings;
      op.walk([&](Operation *user) {
        for (Value operand : user->getOperands()) {
          Value delayed = delayResolver.resolveForStage(operand, stageIdx);
          if (!delayed)
            continue;
          Value current = mapping.lookup(operand);
          if (delayed != current) {
            savedMappings.emplace_back(operand, current);
            mapping.map(operand, delayed);
          }
        }
      });

      LogicalResult opResult = success();
      // Recursive body-processor: handles ops inside the current pipeline
      // stage, including nested `loopschedule.if`. The `gate` argument is
      // what a store's `wr_en` (and a load's `rd_en`) gets gated by —
      // `stageCE[stageIdx]` at the top level, AND'd with the condition
      // when we descend into an if body. If-region results are forwarded
      // unconditionally via `mapping` (the hardware treats the body's
      // computation as always happening; the predication only affects
      // when effects reach memory). `rawGate` mirrors `gate` but is built
      // from the UN-stall-gated stageCE — stall terms derived from it
      // cannot form a combinational loop through `notStall`.
      std::function<LogicalResult(Operation *, Value, Value)> processOp =
          [&](Operation *inner, Value gate, Value rawGate) -> LogicalResult {
        if (isa<LoopScheduleYieldOp, LoopScheduleIterArgUpdateOp>(inner))
          return success();
        if (auto ifOp = dyn_cast<LoopScheduleIfOp>(inner)) {
          Value cond = mapping.lookup(ifOp.getCond());
          Value innerGate =
              comb::AndOp::create(hwBuilder, loc, gate, cond);
          Value innerRaw =
              comb::AndOp::create(hwBuilder, loc, rawGate, cond);
          for (auto &nested : ifOp.getBody().front()) {
            if (auto yieldOp = dyn_cast<LoopScheduleYieldOp>(&nested)) {
              for (auto [res, val] :
                   llvm::zip(ifOp.getResults(), yieldOp.getOperands())) {
                mapping.map(res, mapping.lookup(val));
                // What an `if` yields of a read is the read's data still,
                // and comes when that does.
                if (localLoadResults.count(val))
                  localLoadResults.insert(res);
              }
              continue;
            }
            if (failed(processOp(&nested, innerGate, innerRaw)))
              return failure();
          }
          return success();
        }
        if (auto storeOp = dyn_cast<HWStoreLoweringInterface>(inner)) {
          // Dynamic store issue is a single-cycle pulse on a cycle the
          // memory will accept it: gate wr_en with the port's acceptance
          // `ready` and stall the pipeline while the memory won't take the
          // request. This covers posted (no_wait) and blocking stores alike
          // — a blocking store's completion is tracked by its expect's done
          // counter at the dest stage, not by holding wr_en.
          Value storeGate = gate;
          if (auto si = dyn_cast<loopschedule::StoreInterface>(inner)) {
            if (si.isDynamic()) {
              auto pIt = memPorts.find(storeOp.getMemoryValue());
              if (pIt != memPorts.end() && pIt->second.ready) {
                Value ready = pIt->second.ready;
                storeGate =
                    comb::AndOp::create(hwBuilder, loc, storeGate, ready);
                postedReadyStalls.push_back({rawGate, ready});
              }
            }
          }
          return handleHWStore(storeOp, hwBuilder, mapping, storeGate,
                                  perStagePorts[stageIdx]);
        }
        if (auto loadOp = dyn_cast<HWLoadLoweringInterface>(inner)) {
          // Every memref-backed load is a latency-1 registered read:
          // local hlmems by construction, and external ports by the
          // BRAM-port contract (the external memory's output register
          // provides the 1-cycle delay, so no stage register is added).
          if (auto ls = dyn_cast<LoopScheduleLoadOp>(inner))
            localLoadResults.insert(ls.getResult());
          if (loadOp.requiresReadEnable() && loadOp.getReadLatency() > 0)
            localLoadResults.insert(loadOp.getResult());
          // Dynamic load issue is a single-cycle pulse like stores. Use the
          // stall-gated `gate`, NOT the raw stageCE: a request held across
          // stall cycles re-issues on a queue-style engine — an AXI master
          // accepts a NEW read every cycle rd_en stays high (duplicate
          // ARs, caught by the axi_copy end-to-end test).
          Value loadGate = gate;
          // Acceptance backpressure for pipelined dynamic loads: with the
          // expect at +latency, several requests are in flight at once, so
          // a full read queue (AXI) or a busy arbiter lane (on-chip) must
          // stall issue rather than drop the request.
          {
            auto pIt = memPorts.find(loadOp.getMemoryValue());
            if (pIt != memPorts.end() && pIt->second.ready) {
              Value ready = pIt->second.ready;
              loadGate =
                  comb::AndOp::create(hwBuilder, loc, loadGate, ready);
              postedReadyStalls.push_back({rawGate, ready});
            }
          }
          if (failed(handleHWLoad(loadOp, hwBuilder, mapping,
                                  perStagePorts[stageIdx], loadGate)))
            return failure();
          if (slowReadLatency(loadOp)) {
            if (loadOp.getReadLatency() > 2)
              return loadOp->emitError("a static read in a pipeline takes at "
                                       "most 2 cycles, and not ")
                     << loadOp.getReadLatency();
            ++numSlowReads;
            if (mayStall)
              mapping.map(loadOp.getResult(),
                        keepWhileStalled(
                            hwBuilder, loc, mapping.lookup(loadOp.getResult()),
                            stall, stalled, clk, rst,
                            namePrefix + "_read" + Twine(numSlowReads - 1),
                            namePrefix));
          }
          return success();
        }
        // A shared operator's operands are selected by the stage's own
        // enable, stalls included: the stall cone (the dynamic ports'
        // handshakes) stays out of the operator's input path.
        return emitComputeOp(
            inner, hwBuilder, mapping,
            hwBody->getParentOp()->getParentOfType<ModuleOp>(), clk, rst,
            /*opCE=*/notStall, /*shareGate=*/gate, /*selectGate=*/rawGate);
      };
      // Use the stall-gated stage CE as the write-/read-enable gate so
      // memory requests don't re-fire when the pipeline idles on !done.
      // The raw stageCE rides along for loop-free stall terms.
      opResult = processOp(&op, effectGate[stageIdx], stageCE[stageIdx]);

      for (auto &sm : llvm::reverse(savedMappings))
        mapping.map(sm.first, sm.second);

      if (failed(opResult))
        return failure();
    }

    auto regOp = cast<LoopScheduleYieldOp>(body.getTerminator());
    // What this stage reads for `val`: the copy of an earlier stage's value
    // for this cycle.
    auto readInStage = [&](Value val) {
      Value delayed = delayResolver.resolveForStage(val, stageIdx);
      return delayed ? delayed : mapping.lookup(val);
    };

    // Resolve the condition backedge from the producing stage's *unregistered*
    // condition value: the loop's combinational gate should not be delayed by
    // the pipeline registers. The condition is one of the producing stage's
    // results, which corresponds to the register operand at the same index.
    if (stageIdx == condStageIdx) {
      auto condResult = cast<OpResult>(condTermVal);
      Value condResolved =
          readInStage(regOp.getOperand(condResult.getResultNumber()));
      // The pipeline's exit compare can carry a launch-invariant bound
      // cone (matmul's 64-bit sign-guarded `n` select — 8 LOOKAHEAD8 of
      // it, the synthesis worst path) combinationally into pip_done and
      // the WAIT guard. Same frontier registration as the sequential
      // levels' conditions, same zero-latency argument: the scalar is
      // stable before start, and no pipeline launches (pre-armed or
      // not) earlier than one cycle after it.
      if (launchStableRoots) {
        DenseMap<Value, Value> pipBoundRegCache;
        unsigned pipBoundRegCounter = 0;
        registerLaunchInvariantFrontier(condResolved, builder, hwBody, clk,
                                        rst, *launchStableRoots, namePrefix,
                                        pipBoundRegCache, pipBoundRegCounter);
      }
      condValueBE.setValue(condResolved);
      // Refresh the local condValue handle: BackedgeBuilder's RAUW updates
      // the underlying placeholder's uses, but the local Value snapshot still
      // points at the (now-orphaned) cast op.
      condValue = Value(condValueBE);
      // So does the kill bit of the condition's own stage.
      if (condStageIdx > 0)
        killAtStage[condStageIdx] = condValue;
    }

    for (auto [regIdx, val] : llvm::enumerate(regOp.getOperands())) {
      Value result = stageOp.getResult(regIdx);
      // A result that only passes an earlier stage's register on is that
      // register's value, which its consumers read through the copies the
      // resolver keeps (one per II cycles), not a register per stage.
      // A holding value keeps a register of its own, written by its stage.
      if (!holdingStageValues.contains(result))
        if (Value root = delayResolver.forward(result, val)) {
          mapping.map(result, mapping.lookup(root));
          continue;
        }

      // The register's D input should see the delayed view for this stage
      // as well, in case the register is a direct pass-through of an
      // earlier stage's value.
      Value mappedVal = readInStage(val);

      if (localLoadResults.count(val)) {
        // Local hlmem read (latency=1) already provides the 1-cycle delay.
        // Map the stage result directly to rdData — no extra register.
        mapping.map(stageOp.getResult(regIdx), mappedVal);
        continue;
      }

      // A latent operator-library op (e.g. multi-cycle multiplier) has
      // its own internal pipeline: wrapper.OUTPUT at cycle T is the
      // result of inputs dispatched at cycle T-L. Capturing that output
      // at stage-J's cycle J would latch the wrapper output for a
      // cycle-(J-L) input (undefined for iter 0). Skip the stage
      // register here: stage-J+L consumers read the wrapper output
      // directly, and later ones a delay register that captures it in
      // stage J+L (`resolveForStage`, `firstReadable`).
      if (stageValueCycleLatency(val, stageOp, operatorLibrary) > 0) {
        mapping.map(stageOp.getResult(regIdx), mappedVal);
        continue;
      }

      std::string regName = (namePrefix + "_s" + std::to_string(stageIdx) +
                             "_r" + std::to_string(regIdx))
                                .str();

      // Stall-gated so iter_args / inter-stage values don't advance
      // during a multi-bank arbiter stall. The arbiter's address latch
      // (in `--amc-to-hw`'s arbiter lowering) keeps the in-flight
      // requests pointing at iter K's addresses across the stall;
      // gating the iter_arg register here keeps the live-address path
      // pointing at the same iter so a fresh issue at consume cycle
      // sees iter K+1's addresses instead of iter K+S.
      //
      // A stage register carries its value into the next stages: the first
      // register of its delay line, shifting with the rest of it with no
      // reset, so synthesis can put a long chain in shift-register LUTs.
      // At II > 1 one read past the next cycle holds its value through the
      // II, written in its stage's phase (see CrossStageValueResolver).
      // Only one read after the loop or its iteration (a loop result, an
      // iter-arg's update) holds its value between its stage's firings, on
      // its stage's CE.
      bool holding = holdingStageValues.contains(result);
      bool held = holding || lastRead.lookup(result) > stageIdx + 1;
      Value reg;
      if (holding)
        reg = seq::CompRegClockEnabledOp::create(
            hwBuilder, loc, mappedVal, clk, gatedStageCE[stageIdx], rst,
            createZeroConstant(hwBuilder, loc, mappedVal.getType()), regName);
      else
        reg = seq::CompRegClockEnabledOp::create(
            hwBuilder, loc, mappedVal, clk,
            held ? delayResolver.shiftEnable(stageIdx) : notStall, regName);
      mapping.map(result, reg);
      delayResolver.noteStageRegister(result, held);
    }
  }

  hwBuilder.setInsertionPointToEnd(hwBody);

  // When II < #stages, stageCE signals form a shift-chain: stageCE[s+1] =
  // CompReg(stageCE[s]). In steady state, stageCE[s] pulses on cycles s,
  // s+II, s+2*II, ..., so two stages s1 < s2 fire on the SAME cycle only
  // when (s2 - s1) % II == 0. The muxStageMemPorts priority mux correctly
  // arbitrates stages that fire on different cycles — it only fails for
  // stages in the same mod-II class. Reject only genuine collisions.
  if (II < stages.size()) {
    for (auto &entry : memPorts) {
      SmallVector<SmallVector<unsigned>> classes(II);
      for (unsigned s = 0; s < stages.size(); ++s) {
        auto it = perStagePorts[s].find(entry.first);
        if (it == perStagePorts[s].end())
          continue;
        const MemPortMapping &ports = it->second;
        bool hasAddr =
            llvm::any_of(ports.addrs, [](Value v) { return (bool)v; });
        if (hasAddr || ports.wrData || ports.wrEn)
          classes[s % II].push_back(s);
      }
      for (auto &cls : classes) {
        if (cls.size() > 1)
          return pipOp.emitError()
                 << "pipeline with II=" << II << " and " << stages.size()
                 << " stages has stages " << cls[0] << " and " << cls[1]
                 << " accessing the same memory on the same cycle "
                 << "(s1 ≡ s2 mod II); increase II or partition the memory";
      }
    }
  }

  muxStageMemPorts(hwBuilder, loc, clk, rst, perStagePorts, stageCE, memPorts);

  // Iter-arg init delivery. Historically each iter_arg's value was a
  // combinational mux `first_iter_s<fs> ? init : feedback` driving the
  // backedge, so a 1-bit per-stage first_iter flop fanned out across
  // every consumer bit of every iter_arg (bitwidth x iter_args loads —
  // a fanout-97 net on doitgen's accumulator) and the mux logic sat in
  // front of the accumulator's carry chain on the critical path.
  //
  // Instead, PRELOAD the feedback register with the init value on a
  // delayed copy of the start pulse and resolve the backedge to the
  // register output directly: no datapath mux, no first_iter fanout.
  //
  // Preload phasing: for a start pulse in cycle T, stage u first fires
  // (consumers sample, captures land) during cycle T+1+u — `active`
  // rises at T+1 and stageCE[u] is activeCE delayed u cycles, all on
  // notStall-gated flops that freeze in lockstep with the preload delay
  // chain during stalls. Preloading on start delayed by d lands the
  // init at the END of cycle T+d, register-readable from T+1+d — one
  // full cycle before the earliest consumer fire at T+1+u, u >= d. The
  // depth d = firstIterArgUseOffset matches the early child_start
  // peephole's init-timing guard exactly: the peephole only guarantees
  // a same-frame-produced init is readable at cycle start + firstUse,
  // so sampling any earlier would latch garbage on peephole-started
  // pipelines (the doitgen accumulator case).
  //
  // Forced/fallback cases:
  //  * an iter_arg feeding the loop condition combinationally must
  //    present init from T+1 (the condition gates activeCE from the
  //    first post-start cycle, reading the backedge unregistered), so
  //    its depth is forced to 0 — the same timing the old mux gave,
  //    whose first_iter re-armed at the end of the start cycle;
  //  * when firstUse > feedbackStage (preload could sample an init the
  //    peephole never proved ready) or the feedback is not a plain
  //    stage register (local hlmem reads, latent operator outputs,
  //    passthroughs), fall back to the historical first_iter mux,
  //    built lazily below.
  //
  // The preload is edge-triggered by the start pulse rather than
  // derived from CE history, which structurally removes the run-N>0
  // stall hazard the old first_iter clear had (the clear had to use the
  // stall-gated CE or run N>0 of stall-heavy AXI loops read the
  // previous run's final accumulator instead of init).
  SmallVector<Value> firstIterPerStage(stages.size());
  auto getFirstIter = [&](unsigned s) -> Value {
    if (firstIterPerStage[s])
      return firstIterPerStage[s];
    // 1 on reset, re-arms to 1 on start, clears the first time
    // gatedStageCE[s] genuinely fires (the raw stageCE only means
    // "stage occupied" and freezes high across stalls).
    Backedge be = bb.get(hwBuilder.getI1Type());
    Value notCE = comb::createOrFoldNot(hwBuilder, loc, gatedStageCE[s]);
    Value sticky = comb::AndOp::create(hwBuilder, loc, Value(be), notCE);
    Value nxt = comb::OrOp::create(hwBuilder, loc, startSignal, sticky);
    auto reg = seq::CompRegOp::create(
        hwBuilder, loc, nxt, clk, rst, trueConst,
        hwBuilder.getStringAttr(
            (namePrefix + "_first_iter_s" + std::to_string(s)).str()));
    be.setValue(reg);
    firstIterPerStage[s] = reg;
    return reg;
  };

  // Lazily grown chain of notStall-gated start-pulse delays. Assumes the
  // 1-cycle start pulse contract the old first_iter re-arm also relied
  // on.
  SmallVector<Value> startDelayChain = {startSignal};
  auto getStartDelayed = [&](unsigned d) -> Value {
    while (startDelayChain.size() <= d)
      startDelayChain.push_back(seq::CompRegClockEnabledOp::create(
          hwBuilder, loc, startDelayChain.back(), clk, notStall, rst,
          falseConst,
          hwBuilder.getStringAttr((namePrefix + "_preload_start_d" +
                                   std::to_string(startDelayChain.size()))
                                      .str())));
    return startDelayChain[d];
  };

  // Conservative backward slice of the condition's combinational cone
  // over the source IR: stage-result crossings are registered and stop
  // the walk; every stages-block argument reached is an iter_arg the
  // condition reads combinationally at T+1.
  DenseSet<unsigned> condConeArgs;
  {
    SmallVector<Value> worklist;
    if (auto condResult = dyn_cast<OpResult>(condTermVal);
        condResult && isa<LoopScheduleAtOp>(condResult.getOwner()))
      worklist.push_back(stages[condStageIdx].getYieldOp().getOperands()
                             [condResult.getResultNumber()]);
    else
      worklist.push_back(condTermVal);
    DenseSet<Value> seen;
    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      if (!v || !seen.insert(v).second)
        continue;
      if (auto barg = dyn_cast<BlockArgument>(v)) {
        if (barg.getOwner() == &pipOp.getStagesBlock())
          condConeArgs.insert(barg.getArgNumber());
        continue;
      }
      Operation *def = v.getDefiningOp();
      if (!def || isa<LoopScheduleAtOp>(def) || !pipOp->isAncestor(def))
        continue; // registered stage result / defined outside: stop.
      for (Value operand : def->getOperands())
        worklist.push_back(operand);
    }
  }

  // A dynamic load's value read past its expect's stage, where it is the
  // load's own response only: an iter-arg's update, which the next
  // iteration reads later (deriche's `xm1 = imgIn[i][j]`, every iteration
  // of which read its own `x` off the FIFO), or a loop result, read after
  // the drain. Inlining left it the load's result, or a slot of its issue
  // stage. Returns the load's (live) value and its expect stage, if `v`
  // is one, through bitcasts and `if`s.
  auto dynLoadValue =
      [&](Value v) -> std::optional<std::pair<Value, unsigned>> {
    Value inner = v;
    if (auto res = dyn_cast<OpResult>(v))
      if (auto at = dyn_cast<LoopScheduleAtOp>(res.getOwner()))
        inner = at.getYieldOp().getOperand(res.getResultNumber());
    Operation *load = producingOp(inner);
    auto it =
        load ? dynLoadExpectStage.find(load) : dynLoadExpectStage.end();
    if (it == dynLoadExpectStage.end() || it->second >= stages.size())
      return std::nullopt;
    return std::make_pair(mapping.lookup(v), it->second);
  };
  // The iter-args' captures, written in the expect's stage as a stage
  // register is in its own.
  DenseMap<Value, Value> dynLoadHolds;
  // And those of operators' results, with the stage they are written in.
  DenseMap<Value, std::pair<Value, unsigned>> operatorHolds;
  // Whether an iteration is in stage `s`, or that many cycles on if there are
  // fewer stages.
  SmallVector<Value> occupied(stageCE.begin(), stageCE.end());
  auto occupiedAt = [&](unsigned s) {
    while (occupied.size() <= s)
      occupied.push_back(seq::CompRegClockEnabledOp::create(
          hwBuilder, loc, occupied.back(), clk, notStall, rst, falseConst,
          hwBuilder.getStringAttr((namePrefix + "_past_stage_" +
                                   std::to_string(occupied.size()))
                                      .str())));
    return occupied[s];
  };

  auto pipIterArgUpdates = loopschedule::getIterArgUpdatesInOrder(pipOp);

  // --- Analysis (no mutation): per iter-arg, can it take the
  // feedback-register preload path, and is its init a compile-time
  // constant? Pre-arm (loading inits at the previous invocation's DRAIN
  // edge instead of the launch edge, so stage 0 can issue in the launch
  // cycle) is ALL-OR-NOTHING: a single launch-edge-armed argument under
  // issue-at-launch would be read one cycle before its init lands. An
  // argument nothing reads (its only use names it in its own update, e.g.
  // a multiply-accumulate's running value, which lives in the core and is
  // carried only to leave the loop) has no init to deliver and takes no
  // part.
  struct IterArgPreloadInfo {
    Value init;
    Value feedback;
    seq::CompRegClockEnabledOp feedbackReg;
    unsigned feedbackStage = 0;
    unsigned d = 0;
    bool unread = false;
    bool canPreload = false;
    bool constantInit = false;
  };
  SmallVector<IterArgPreloadInfo> argInfos(numIterArgs);
  {
    // Simulates the preloadedRegs reuse-compat bookkeeping of the apply
    // pass so analysis and application agree exactly.
    DenseMap<Operation *, std::pair<Value, unsigned>> reuseSim;
    for (unsigned i = 0; i < numIterArgs; ++i) {
      IterArgPreloadInfo &info = argInfos[i];
      info.init = mapping.lookup(pipOp.getInits()[i]);
      info.unread = llvm::all_of(
          pipOp.getStagesBlock().getArgument(i).getUses(), [](OpOperand &use) {
            auto update = dyn_cast<LoopScheduleIterArgUpdateOp>(use.getOwner());
            return update && &use == &update.getIterArgMutable();
          });
      if (info.unread)
        continue;
      Value termVal =
          pipIterArgUpdates[i]
              ? loopschedule::getIterArgPhaseResult(pipIterArgUpdates[i])
              : Value{};
      info.feedback = mapping.lookup(termVal);
      // The feedback value is produced at some stage; the init must stay
      // visible until that stage has fired at least once. If the feedback
      // isn't a stage result (shouldn't happen for well-formed
      // pipelines), fall back to stage 0.
      if (auto opResult = dyn_cast<OpResult>(termVal)) {
        if (auto stage = dyn_cast<LoopScheduleAtOp>(opResult.getOwner())) {
          for (unsigned s = 0; s < stages.size(); ++s)
            if (stages[s] == stage) {
              info.feedbackStage = s;
              break;
            }
        }
      }
      if (auto held = dynLoadValue(termVal)) {
        auto [live, stage] = *held;
        Value &hold = dynLoadHolds[termVal];
        if (!hold)
          hold = seq::CompRegClockEnabledOp::create(
              hwBuilder, loc, live, clk, gatedStageCE[stage], rst,
              createZeroConstant(hwBuilder, loc, live.getType()),
              hwBuilder.getStringAttr((namePrefix + "_dynload_hold_" +
                                       std::to_string(dynLoadHolds.size() - 1))
                                          .str()));
        info.feedback = hold;
        info.feedbackStage = stage;
      }
      // An operator's output is its result in the cycle that is ready, and then
      // that of whatever its inputs show. The next iteration reads it there if it
      // comes for it in that very cycle. With an II longer than that (its memory
      // ports', or one asked for) it comes later, and takes it from a register.
      // So does it with what a memory gave, if that has given anything since.
      if (auto result = dyn_cast<OpResult>(termVal))
        if (auto stage = dyn_cast<LoopScheduleAtOp>(result.getOwner())) {
          Value yielded = stage.getYieldOp().getOperand(result.getResultNumber());
          Operation *def = producingOp(yielded);
          bool isRead = isa_and_nonnull<LoadInterface, LoopScheduleLoadOp>(def);
          unsigned latency = 0;
          if (def && !isRead)
            latency = stageValueCycleLatency(yielded, stage, operatorLibrary);
          else if (def && stage->isAncestor(def) && !isSeqDynAccess(def))
            latency = slowReadLatency(def).value_or(1);
          unsigned ready = info.feedbackStage + latency;
          SmallVector<unsigned> reads = iterArgReadStages(pipOp, i);
          unsigned ii = pipOp.getII();
          bool isLater = llvm::any_of(
                   reads, [&](unsigned r) { return r + ii > ready; }),
               isAtReady = llvm::any_of(
                   reads, [&](unsigned r) { return r + ii <= ready; });
          if (isRead && latency > 0 && !sharesMemory(def, pipOp))
            isLater = llvm::any_of(reads, [&](unsigned r) { return r >= ready; });
          if (latency > 0 && isLater) {
            Value live = info.feedback;
            auto &[hold, stageOfHold] = operatorHolds[termVal];
            if (!hold) {
              Value enable = ready < stages.size()
                                 ? gatedStageCE[ready]
                                 : (Value)comb::AndOp::create(
                                       hwBuilder, loc, occupiedAt(ready),
                                       notStall);
              hold = seq::CompRegClockEnabledOp::create(
                  hwBuilder, loc, live, clk, enable, rst,
                  createZeroConstant(hwBuilder, loc, live.getType()),
                  hwBuilder.getStringAttr((namePrefix + "_carried_" +
                                           std::to_string(operatorHolds.size() - 1))
                                              .str()));
            }
            info.feedback =
                isAtReady ? comb::MuxOp::create(hwBuilder, loc,
                                                occupiedAt(ready), live, hold)
                                .getResult()
                          : hold;
            if (!isAtReady && ready < stages.size())
              info.feedbackStage = ready;
          }
        }

      unsigned firstUse = firstIterArgUseOffset(pipOp, i);
      info.d = condConeArgs.contains(i) ? 0u
               : firstUse == UINT_MAX   ? info.feedbackStage
                                        : firstUse;

      info.feedbackReg =
          info.feedback
              ? info.feedback.getDefiningOp<seq::CompRegClockEnabledOp>()
              : seq::CompRegClockEnabledOp();
      info.canPreload = info.feedbackReg && info.d <= info.feedbackStage &&
                        info.init != Value(iterArgBackedges[i]);
      if (info.canPreload) {
        if (auto it = reuseSim.find(info.feedbackReg); it != reuseSim.end())
          info.canPreload =
              it->second.first == info.init && it->second.second <= info.d;
        else
          info.canPreload = info.feedbackReg.getClockEnable() ==
                            gatedStageCE[info.feedbackStage];
      }
      if (info.canPreload)
        reuseSim[info.feedbackReg] = {info.init, info.d};

      // Pre-armable only when the init is a constant: constants are
      // cloned into the module, so the value cannot be a live cap_N port
      // — and a cap-derived init would sample the parent's PRE-advance
      // value, because the parent's iter_advance edge IS this pipeline's
      // drain edge.
      Operation *srcDef = pipOp.getInits()[i].getDefiningOp();
      info.constantInit =
          srcDef && srcDef->hasTrait<mlir::OpTrait::ConstantLike>();
    }
  }

  // --- Decision.
  bool preArm = allowPreArm;
  for (IterArgPreloadInfo &info : argInfos)
    preArm = preArm && (info.unread || (info.canPreload && info.constantInit));

  // --- Apply. Pre-arm mode: ONE shared drain-level pulse (resolved after
  // the drain/store-tail logic below) selects the init into every
  // feedback register through the idle window, and the register's RESET
  // value becomes the init so the first-ever invocation is pre-armed
  // too. The historical mode is byte-identical to before.
  std::optional<Backedge> preArmPulseBE;
  if (preArm && numIterArgs > 0)
    preArmPulseBE = bb.get(hwBuilder.getI1Type());
  // Registers already preloaded: init value + pulse depth, so a second
  // iter_arg resolving to the same register can reuse the preload only
  // when it is provably compatible.
  DenseMap<Operation *, std::pair<Value, unsigned>> preloadedRegs;
  for (unsigned i = 0; i < numIterArgs; ++i) {
    IterArgPreloadInfo &info = argInfos[i];
    if (info.unread) {
      iterArgBackedges[i].setValue(info.init);
      continue;
    }
    if (info.canPreload) {
      auto feedbackReg = info.feedbackReg;
      if (!preloadedRegs.count(feedbackReg)) {
        assert(!preArm || info.constantInit);
        Value pulse = preArm ? Value(*preArmPulseBE) : getStartDelayed(info.d);
        Value newD = comb::MuxOp::create(hwBuilder, loc, pulse, info.init,
                                         feedbackReg.getInput());
        Value newCE = comb::OrOp::create(
            hwBuilder, loc, feedbackReg.getClockEnable(), pulse);
        feedbackReg.getInputMutable().assign(newD);
        feedbackReg.getClockEnableMutable().assign(newCE);
        if (preArm)
          feedbackReg.getResetValueMutable().assign(info.init);
        preloadedRegs[feedbackReg] = {info.init, info.d};
      }
      iterArgBackedges[i].setValue(feedbackReg);
      continue;
    }
    assert(!preArm && "pre-arm is all-or-nothing; fallback paths are "
                      "launch-edge-timed and would be read early");
    // The init stays until the first iteration has read it, which is past
    // the update's stage where a multi-cycle operator makes the new value.
    // (The next iteration reads that one, so after all of these.)
    unsigned lastInitStage = info.feedbackStage;
    SmallVector<unsigned> reads = iterArgReadStages(pipOp, i);
    for (unsigned s = lastInitStage + 1; s < stages.size(); ++s)
      if (llvm::is_contained(reads, stages[s].getOffset()))
        lastInitStage = s;
    Value muxed = comb::MuxOp::create(
        hwBuilder, loc, getFirstIter(lastInitStage), info.init, info.feedback);
    iterArgBackedges[i].setValue(muxed);
  }

  // Resolve the issue gate: pre-armed pipelines admit the launch cycle
  // through the machine's REGISTERED issue arm (`preArmIssue` — equal to
  // the Moore child_start decode, but a register Q, so the CE cone's
  // sources stay flops: the combinational decode here measured −164 ps
  // on the vadd class / −124 ps on matmul_tiled_n). Declined pipelines
  // resolve to the plain historical `active` and the backedge leaves no
  // trace in the emitted IR.
  if (issueGateBE)
    issueGateBE->setValue(
        preArm ? comb::OrOp::create(hwBuilder, loc, active, preArmIssue)
               : active);
  if (preArm) {
    ++numPreArmedPipelines;
    LLVM_DEBUG(llvm::dbgs()
               << "pre-armed pipeline: " << namePrefix << "\n");
  }

  // Map pipeline results. Under pre-arm the drain edge that re-arms the
  // feedback registers with their inits is the SAME edge on which the
  // final iteration's values are last readable — but consumers (a post
  // frame's store, the parent's iter-arg update, an await capture) read
  // the results one or more cycles AFTER done, when a pre-armed feedback
  // register already holds its init again (the two-store epilogue kernel
  // returned its output untouched exactly this way). Latch every result
  // into a dedicated hold register on the one-shot drain pulse: the hold
  // captures the final value on the very edge the feedback register
  // reloads, and stays stable until the next invocation's drain. Unused
  // holds die in canonicalization (no inner sym).
  //
  // A result a multi-cycle operator produces is that operator's output,
  // valid on the one cycle its iteration reaches J + L (the stages read it
  // there, see CrossStageValueResolver). The operator keeps running after
  // the drain (its CE is the stall gate) on whatever its inputs hold — an
  // accumulator adds its last operand again every cycle — so latch the
  // result whenever a live iteration reaches that cycle; the last one's
  // stays. `live[t]`: a live iteration is at stage t, which past the last
  // stage the stage-CE chain and its kill bit continue in lockstep. Such a
  // latch is a register of its own, which pre-arm does not reload, so it
  // takes no hold (it captures on the drain edge, where a hold would
  // sample its previous value).
  SmallVector<Value> live;
  auto liveAt = [&](unsigned t) {
    while (live.size() <= t) {
      unsigned s = live.size();
      if (s >= stages.size())
        live.push_back(seq::CompRegClockEnabledOp::create(
            hwBuilder, loc, live.back(), clk, notStall, rst, falseConst,
            hwBuilder.getStringAttr(
                (namePrefix + "_live_s" + std::to_string(s)).str())));
      else if (killAtStage[s])
        live.push_back(comb::AndOp::create(hwBuilder, loc, stageCE[s],
                                           killAtStage[s]));
      else
        live.push_back(stageCE[s]);
    }
    return live[t];
  };
  // A runtime trip count can be zero, and the loop then returns its
  // iter-args' inits, while the values above are whatever an earlier
  // invocation left in the stage registers and latches. `ran`: a live
  // iteration got past the condition in this invocation; without one, a
  // result is its init, sampled when the iter-arg preload samples it (the
  // init is only guaranteed readable from there).
  // (Results stand for the iter-args position by position, as
  // SCFToLoopSchedule builds them.)
  Value ran;
  if (!pipOp.getTripCount() && pipOp.getNumResults() == numIterArgs &&
      llvm::equal(pipOp.getResultTypes(), pipOp.getInits().getTypes())) {
    Backedge ranBE = bb.get(hwBuilder.getI1Type());
    Value passed = comb::AndOp::create(hwBuilder, loc,
                                       liveAt(condStageIdx), notStall);
    Value kept = comb::AndOp::create(
        hwBuilder, loc, Value(ranBE),
        comb::createOrFoldNot(hwBuilder, loc, startSignal));
    ran = seq::CompRegOp::create(
        hwBuilder, loc, comb::OrOp::create(hwBuilder, loc, passed, kept),
        clk, rst, falseConst,
        hwBuilder.getStringAttr((namePrefix + "_ran").str()));
    ranBE.setValue(ran);
  }
  unsigned resultLatchIdx = 0;
  unsigned resultHoldIdx = 0;
  for (auto [idx, result, termResult] : llvm::enumerate(
           pipOp.getResults(), terminatorOp.getResults())) {
    Value mapped = mapping.lookup(termResult);
    bool latched = false;
    if (auto stageResult = dyn_cast<OpResult>(termResult)) {
      auto stageOp = dyn_cast<LoopScheduleAtOp>(stageResult.getOwner());
      Operation *def =
          stageOp ? producingOp(stageOp.getYieldOp().getOperand(
                        stageResult.getResultNumber()))
                  : nullptr;
      unsigned latency =
          def && !isa<LoadInterface, LoopScheduleLoadOp>(def)
              ? computeOpCycleLatency(def, operatorLibrary)
              : 0;
      // The cycle the value is the live iteration's: its producer's
      // latency past its stage, or a dynamic load's expect stage.
      std::optional<unsigned> readyAt;
      if (latency > 0)
        readyAt = (llvm::find(stages, stageOp) - stages.begin()) + latency;
      else if (auto held = dynLoadValue(termResult))
        readyAt = held->second;
      // Or a read's, whose memory may give another answer before the loop
      // ends, or to what runs after it, before the result is used.
      else if (def && stageOp->isAncestor(def) && !isSeqDynAccess(def) &&
               isa<LoadInterface, LoopScheduleLoadOp>(def))
        readyAt = (llvm::find(stages, stageOp) - stages.begin()) +
                  slowReadLatency(def).value_or(1);
      if (readyAt) {
        Value latch = comb::AndOp::create(hwBuilder, loc, liveAt(*readyAt),
                                          notStall);
        mapped = seq::CompRegClockEnabledOp::create(
            hwBuilder, loc, mapped, clk, latch, rst,
            createZeroConstant(hwBuilder, loc, mapped.getType()),
            hwBuilder.getStringAttr((namePrefix + "_result_r" +
                                     std::to_string(resultLatchIdx++))
                                        .str()));
        latched = true;
      }
    }
    if (ran) {
      Value init = argInfos[idx].init;
      Operation *initDef = pipOp.getInits()[idx].getDefiningOp();
      if (!initDef || !initDef->hasTrait<mlir::OpTrait::ConstantLike>())
        init = seq::CompRegClockEnabledOp::create(
            hwBuilder, loc, init, clk, getStartDelayed(argInfos[idx].d), rst,
            createZeroConstant(hwBuilder, loc, init.getType()),
            hwBuilder.getStringAttr(
                (namePrefix + "_init_r" + std::to_string(idx)).str()));
      mapped = comb::MuxOp::create(hwBuilder, loc, ran, mapped, init);
    }
    // A latched result is no feedback register (pre-arm does not reload
    // it), and it captures on the drain edge itself: a hold sampling it
    // there would take the previous invocation's value.
    if (preArmPulseBE && !latched) {
      Value zero = createZeroConstant(hwBuilder, loc, mapped.getType());
      mapped = seq::CompRegClockEnabledOp::create(
          hwBuilder, loc, mapped, clk, Value(*preArmPulseBE), rst, zero,
          hwBuilder.getStringAttr(
              (namePrefix + "_result_hold_" + std::to_string(resultHoldIdx++))
                  .str()));
    }
    mapping.map(result, mapped);
  }

  // Done: the loop has exited (`epilogue`, latched on the exit event and
  // held until the next start) and the pipeline has drained (`busy` low).
  // condEffective was refreshed post-resolution only on the late-condition
  // path; the stage loop's refresh covers condValue for the classic path.
  Value notCondValue = comb::createOrFoldNot(
      hwBuilder, loc, condStageIdx > 0 ? condEffective : condValue);
  Value epilogueTrigger =
      comb::AndOp::create(hwBuilder, loc, active, notCondValue);

  // The epilogue register holds in LOCKSTEP with the stage-CE chain
  // (CE = notStall), like everything `done` is derived from.
  Value notStart = comb::createOrFoldNot(hwBuilder, loc, startSignal);
  Backedge epilogueBE = bb.get(hwBuilder.getI1Type());
  Value epilogueHold =
      comb::AndOp::create(hwBuilder, loc, Value(epilogueBE), notStart);
  Value epilogueNext =
      comb::OrOp::create(hwBuilder, loc, epilogueTrigger, epilogueHold);
  auto epilogueReg = seq::CompRegClockEnabledOp::create(
      hwBuilder, loc, epilogueNext, clk, notStall, rst, falseConst,
      hwBuilder.getStringAttr(namePrefix + "_epilogue"));
  epilogueBE.setValue(epilogueReg);

  // Depth of the pipeline: prefer the schedule's declared iteration latency
  // (which covers result-less tails like static store commits even if no
  // stage spans them); fall back to the stage count for IR without the
  // attribute. Take the max so extra stages (e.g. expect destinations
  // appended after scheduling) still drain fully.
  unsigned pipelineDepth = stages.size();
  if (auto latency = pipOp.getLatency())
    pipelineDepth = std::max<unsigned>(pipelineDepth, *latency);

  // Drained: no iteration at any stage 1 .. depth - 1, by the stage-CE
  // chain (raw, so a squashed launch past the exit drains too) continued
  // past the last stage by `live`, and no iter-arg init capture pending
  // (the start-delay chain past its first register; a zero-trip loop's
  // results are those inits). Done thus rises as the last iteration
  // reaches its cycle `depth`, where a result its last operator produces
  // latches (on that edge, read after done). These are all shift
  // registers, so `busy` takes the OR of what each shifts in, one edge
  // early: it holds their OR in the cycle they hold it, and done is one
  // AND of two registers, as the delay chain it replaces (a register per
  // stage) made it. Stage 0 is left out: from the exit on nothing issues
  // (`active` drops on the exit event), so while `epilogue` is high stage
  // 1 shifts in nothing.
  liveAt(pipelineDepth - 1);
  SmallVector<Value> ahead;
  for (unsigned s = 1; s + 1 < pipelineDepth; ++s)
    ahead.push_back(s + 1 < stages.size() ? stageCE[s] : live[s]);
  for (unsigned d = 1; d + 1 < startDelayChain.size(); ++d)
    ahead.push_back(startDelayChain[d]);
  Value doneComb = Value(epilogueReg);
  if (!ahead.empty()) {
    Value busy = seq::CompRegClockEnabledOp::create(
        hwBuilder, loc, comb::OrOp::create(hwBuilder, loc, ahead, false), clk,
        notStall, rst, falseConst,
        hwBuilder.getStringAttr(namePrefix + "_busy"));
    doneComb = comb::AndOp::create(hwBuilder, loc, doneComb,
                                   comb::createOrFoldNot(hwBuilder, loc, busy));
  }

  // A static-port store commits its write `latency` cycles after issue, but
  // the drain above only covers the pipeline's depth — stages exist at op
  // START times, so without a latency that covers it a tail store's commit
  // window extends past the last stage and `done` would fire before the
  // write lands (inter-loop RAW hazard: the next loop reads stale data).
  // Count the worst store-commit overhang and hold `done` that many extra
  // cycles, from the drain. Dynamic-port stores are excluded: no static
  // count is sufficient for them (they are handled by launch/expect
  // wrapping or, eventually, explicit fences).
  unsigned pipeEnd =
      std::max(pipelineDepth, (unsigned)stages.back().getOffset() + 1);
  unsigned maxStoreEnd = 0;
  for (auto stageOp : stages)
    stageOp.walk([&](Operation *op) {
      if (auto st = dyn_cast<StoreInterface>(op))
        if (!st.isDynamic())
          maxStoreEnd = std::max(
              maxStoreEnd, (unsigned)stageOp.getOffset() + st.getLatency());
    });
  unsigned storeTailCycles = maxStoreEnd > pipeEnd ? maxStoreEnd - pipeEnd : 0;
  for (unsigned i = 0; i < storeTailCycles; ++i) {
    Value tailInput = comb::MuxOp::create(hwBuilder, loc, startSignal,
                                          falseConst, doneComb);
    doneComb = seq::CompRegClockEnabledOp::create(
        hwBuilder, loc, tailInput, clk, notStall, rst, falseConst,
        hwBuilder.getStringAttr(
            (namePrefix + "_store_tail_" + std::to_string(i)).str()));
  }

  // Done cuts through combinationally. doneComb is already exact (the
  // pipeline has drained) and level-held: the epilogue register holds
  // until the next start clears it at the start edge, so like the old
  // registered done it reads 0 from one cycle after child_start — the
  // first cycle any WAIT state can sample it. Registering it here only
  // cost a flat +1 cycle on every launch.
  doneSignal = doneComb;

  // Pre-arm pulse: a ONE-SHOT on the drain edge. done is a LEVEL held
  // through the idle window, and the pulse must last a single cycle
  // because the same edge that re-arms the feedback registers also
  // captures their final values into the result holds above — a held
  // select would overwrite the holds with the inits one edge later. The
  // `~issue_arm` term (the machine's registered launch bit, equal to
  // ~child_start but a flop) keeps the launch cycle itself for the first
  // iteration's own update (stage 0 reads Q = init combinationally at
  // the launch and its result latches on that edge); `~done_prev` limits
  // the pulse to the first drain cycle. Resolved here, past the
  // store-tail chain, so arming never precedes a static store's commit.
  if (preArmPulseBE) {
    Value notArm = comb::createOrFoldNot(hwBuilder, loc, preArmIssue);
    Value doneHeld =
        comb::AndOp::create(hwBuilder, loc, doneSignal, notArm);
    Value donePrev = seq::CompRegOp::create(
        hwBuilder, loc, doneHeld, clk, rst, falseConst,
        hwBuilder.getStringAttr(namePrefix + "_done_prev"));
    Value notDonePrev = comb::createOrFoldNot(hwBuilder, loc, donePrev);
    preArmPulseBE->setValue(
        comb::AndOp::create(hwBuilder, loc, doneHeld, notDonePrev));
  }

  // Phase 3B: resolve the stall backedge. Stall while an expect's dest
  // stage wants to consume but its done counter is empty and no done is
  // arriving this cycle (`expectValid = doneE | count != 0` is
  // combinational, so on-time dones pass with zero overhead). The terms
  // are built from registered signals only (stageCE, memory done, the
  // counter), so no combinational loop through `notStall`.
  // A predicated expect's conditions, now that its stages are lowered: the
  // value each stage reads (its delayed copy where it comes from an earlier
  // stage).
  for (PendingPredicate &pending : pendingPredicates) {
    Value hw = delayResolver.resolveForStage(pending.value, pending.stage);
    if (!hw)
      hw = mapping.lookup(pending.value);
    pending.hw.setValue(hw);
    *pending.slot = hw;
  }

  SmallVector<Value> stallBits;
  for (auto [eIdx, ei] : llvm::enumerate(expectInfos)) {
    if (!expectValid[eIdx])
      continue;
    Value notValid =
        comb::createOrFoldNot(hwBuilder, loc, expectValid[eIdx]);
    Value stallI = comb::AndOp::create(hwBuilder, loc,
                                         stageCE[ei.destStageOffset],
                                         notValid);
    if (Value pred = destPred[eIdx])
      stallI = comb::AndOp::create(hwBuilder, loc, stallI, pred);
    stallBits.push_back(stallI);
  }
  // Posted-issue backpressure: hold the pipeline while a posted (no_wait)
  // access wants to fire into a not-ready memory. The issue gate is the
  // raw (un-stall-gated) stageCE & predication, so the term cannot loop
  // through `notStall`; `ready` is memory/adapter state with no dependence
  // on the pipeline's stall.
  for (auto &[rawGate, ready] : postedReadyStalls) {
    Value notReady = comb::createOrFoldNot(hwBuilder, loc, ready);
    stallBits.push_back(
        comb::AndOp::create(hwBuilder, loc, rawGate, notReady));
  }
  Value stallVal = falseConst;
  if (!stallBits.empty()) {
    stallVal = stallBits.front();
    for (unsigned i = 1; i < stallBits.size(); ++i)
      stallVal =
          comb::OrOp::create(hwBuilder, loc, stallVal, stallBits[i]);
  }
  stallBE.setValue(stallVal);
  if (numSlowReads && !mayStall && !stallBits.empty())
    return pipOp->emitError("stalls, and its reads of two cycles do not know");

  return success();
}

//===----------------------------------------------------------------------===//
// Helper: build hw.module ports and create hw.module
//===----------------------------------------------------------------------===//

/// Shared hw.module creation logic used by both sequential and pipeline paths.
/// Accepts any FunctionOpInterface so both `LoopScheduleFuncSequentialOp` and
/// `LoopScheduleFuncPipelineOp` can flow through unchanged.
static hw::HWModuleOp createHWModule(
    mlir::FunctionOpInterface funcOp, OpBuilder &builder, IRMapping &mapping,
    DenseMap<Value, MemPortMapping> &memPortMap,
    unsigned &clkIdx, unsigned &rstIdx, unsigned &startIdx) {
  auto *ctx = funcOp.getContext();
  auto loc = funcOp.getLoc();

  SmallVector<hw::PortInfo> ports;
  unsigned inputIdx = 0;

  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    if (auto memType = dyn_cast<MemRefType>(arg.getType())) {
      std::string baseName = "mem" + std::to_string(idx);
      Type dataType = memType.getElementType();
      PortArgInfo info = makePortArgInfoFromMemref(arg, memType,
                                                    /*isLocalMem=*/false);
      bool multi = info.numPorts > 1;
      for (unsigned port = 0; port < info.numPorts; ++port) {
        std::string portPrefix = multi ? (baseName + "_p" +
                                           std::to_string(port))
                                       : baseName;
        ports.push_back({{builder.getStringAttr(portPrefix + "_rd_data"),
                           dataType,
                           hw::ModulePort::Direction::Input}});
        inputIdx++;
      }
      appendPortOutputPorts(builder, baseName, info, ports);
    } else if (!hw::isHWValueType(arg.getType())) {
      // An external-memory reference (e.g. !amc.memory_ref) has no scalar HW
      // signal: its interface (BRAM/AXI) ports are appended to this module
      // after its expand_ref adapter is lowered (see bramBoundaries).
      continue;
    } else {
      ports.push_back(
          {{builder.getStringAttr("arg" + std::to_string(idx)), arg.getType(),
            hw::ModulePort::Direction::Input}});
      inputIdx++;
    }
  }

  auto clockType = seq::ClockType::get(ctx);
  ports.push_back(
      {{builder.getStringAttr("clk"), clockType,
        hw::ModulePort::Direction::Input}});
  clkIdx = inputIdx++;

  ports.push_back({{builder.getStringAttr("rst"), builder.getI1Type(),
                     hw::ModulePort::Direction::Input}});
  rstIdx = inputIdx++;

  ports.push_back({{builder.getStringAttr("start"), builder.getI1Type(),
                     hw::ModulePort::Direction::Input}});
  startIdx = inputIdx++;

  // `ready` precedes `done` in the output port list. Both sequential and
  // pipelined func variants drive this port; for sequential it's high in
  // IDLE (no transaction in flight), for pipelined it's high whenever the
  // II window is open (caller can issue a new start). Callers that don't
  // care about back-pressure (e.g. one-shot driver) can ignore it; the
  // testbench wrapper uses it to drive multi-transaction streaming.
  ports.push_back({{builder.getStringAttr("ready"), builder.getI1Type(),
                     hw::ModulePort::Direction::Output}});

  ports.push_back({{builder.getStringAttr("done"), builder.getI1Type(),
                     hw::ModulePort::Direction::Output}});

  for (auto [idx, retType] : llvm::enumerate(funcOp.getResultTypes())) {
    if (isHandleType(retType))
      continue;
    ports.push_back(
        {{builder.getStringAttr("result" + std::to_string(idx)), retType,
          hw::ModulePort::Direction::Output}});
      }

  hw::ModulePortInfo portInfo(ports);
  builder.setInsertionPointAfter(funcOp);

  auto hwMod = hw::HWModuleOp::create(
      builder, loc, builder.getStringAttr(funcOp.getName()), portInfo,
      ArrayAttr{}, {}, StringAttr{}, false);

  for (auto attr : funcOp->getAttrs()) {
    if (attr.getName().strref().starts_with("testbench.") ||
        attr.getName().strref() == "top")
      hwMod->setAttr(attr.getName(), attr.getValue());
  }

  // The loopschedule func ops carry the block-control protocol as an
  // inherent attribute (their `control = <kind>` clause); republish it as a
  // discardable `amc.control_interface` marker on the hw.module for the
  // control-slave wrapper pass and the testbench generator.
  {
    StringAttr ctrl;
    Operation *funcOperation = funcOp.getOperation();
    if (auto seq = dyn_cast<loopschedule::LoopScheduleFuncSequentialOp>(
            funcOperation))
      ctrl = seq.getControlInterfaceAttr();
    else if (auto pipe = dyn_cast<loopschedule::LoopScheduleFuncPipelineOp>(
                 funcOperation))
      ctrl = pipe.getControlInterfaceAttr();
    if (ctrl)
      hwMod->setAttr("amc.control_interface", ctrl);
  }

  // Map function arguments.
  memPortMap.clear();
  Block *hwBody = hwMod.getBodyBlock();
  unsigned hwArgIdx = 0;
  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    if (auto memTy = dyn_cast<MemRefType>(arg.getType())) {
      MemPortMapping mp;
      unsigned numPorts = computeNumPortsFromUsers(arg);
      // Port 0 lands in the top-level fields; remaining ports populate
      // `extraPorts[K-1]`. Address slots are pre-sized so handleHWLoad/
      // Store can index them without re-resizing on first use.
      mp.rdData = hwBody->getArgument(hwArgIdx++);
      mp.addrs.assign(getNumAddrPorts(memTy), Value());
      for (unsigned k = 1; k < numPorts; ++k) {
        PortDrives p;
        p.rdData = hwBody->getArgument(hwArgIdx++);
        p.addrs.assign(getNumAddrPorts(memTy), Value());
        mp.extraPorts.push_back(p);
      }
      memPortMap[arg] = mp;
    } else if (!hw::isHWValueType(arg.getType())) {
      // External-memory reference arg: elided from the signature above, so it
      // consumes no block argument here.
      continue;
    } else {
      mapping.map(arg, hwBody->getArgument(hwArgIdx));
      hwArgIdx++;
    }
  }

  return hwMod;
}

/// Build hw.output with memory ports, ready/done handshake, and return values.
static void buildHWOutput(mlir::FunctionOpInterface funcOp, OpBuilder &builder,
                          Location loc, Block *hwBody, IRMapping &mapping,
                          DenseMap<Value, MemPortMapping> &memPortMap,
                          Value readySignal, Value doneSignal) {
  SmallVector<Value> outputs;

  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    auto memType = dyn_cast<MemRefType>(arg.getType());
    if (!memType)
      continue;
    PortArgInfo info = makePortArgInfoFromMemref(arg, memType,
                                                  /*isLocalMem=*/false);
    appendPortOutputValues(builder, loc, info, arg, memPortMap, outputs);
  }

  // Order matches createHWModule: ready, then done, then results.
  outputs.push_back(readySignal);
  outputs.push_back(doneSignal);

  auto returnOp = cast<loopschedule::LoopScheduleReturnOp>(
      funcOp.getFunctionBody().front().getTerminator());
  for (auto retVal : returnOp.getOperands()) {
    if (isHandleType(retVal.getType()))
      continue;
    if (auto mapped = mapping.lookupOrNull(retVal))
      outputs.push_back(mapped);
    else
      outputs.push_back(createZeroConstant(builder, loc, retVal.getType()));
  }

  hw::OutputOp::create(builder, loc, outputs);
}

/// The name the boundary is ordered by: its first port. Port names are unique
/// within a module, so this is a total order over the boundaries of one kernel.
static StringRef bramBoundaryOrderKey(const loopschedule::BramBoundary &b) {
  if (!b.inputPorts.empty())
    return b.inputPorts.front().getName();
  if (!b.outputPorts.empty())
    return b.outputPorts.front().getName();
  return StringRef();
}

/// Splice the external-memory (BRAM/AXI) boundary ports an `expand_ref` adapter
/// registered onto the kernel `hw.module`: append the interface INPUT ports
/// (resolving each dout backedge to its new block arg) and the interface OUTPUT
/// ports (driven by the adapter's results). Runs after `buildHWOutput` so the
/// appended outputs extend the just-built `hw.output`.
///
/// `bramBoundaries` is keyed by SSA value, so iterating it directly would emit
/// the kernel's boundary ports (and the `amc.axi_bundles` register map derived
/// from them) in POINTER-HASH order — different from run to run for the same
/// input, which is how a pure refactor ended up wobbling downstream synthesis
/// results by ~1%. Order the boundaries by their first port name instead, with
/// a numeric-aware compare so `mem2` precedes `mem10`. Every producer in tree
/// names a boundary after the function argument it came from (`mem<argNo>` for
/// a BRAM arg, `gmem<k>`-style bundles assigned in argument order for m_axi),
/// so this IS argument order, and the per-bundle `<b>_base_addr` boundary sorts
/// just ahead of its own `<b>_m_axi_*` face.
static void appendBramBoundaries(
    hw::HWModuleOp hwMod,
    DenseMap<Value, loopschedule::BramBoundary> &bramBoundaries) {
  Block *body = hwMod.getBodyBlock();
  SmallVector<Attribute> axiBundles;
  SmallVector<loopschedule::BramBoundary *> ordered;
  for (auto &kv : bramBoundaries)
    ordered.push_back(&kv.second);
  llvm::sort(ordered, [](const loopschedule::BramBoundary *a,
                         const loopschedule::BramBoundary *b) {
    return bramBoundaryOrderKey(*a).compare_numeric(bramBoundaryOrderKey(*b)) <
           0;
  });
  for (auto *bp : ordered) {
    auto &b = *bp;
    if (!b.inputPorts.empty()) {
      unsigned base = hwMod.getModuleType().getNumInputs();
      // modifyPorts updates the module TYPE but not the body block args (and it
      // internally re-locs every input arg), so add the matching block args
      // FIRST — at the end, where we insert the ports — to keep type and body
      // consistent, then update the type.
      SmallVector<std::pair<unsigned, hw::PortInfo>> ins;
      for (auto [k, p] : llvm::enumerate(b.inputPorts)) {
        auto arg = body->addArgument(p.type, hwMod.getLoc());
        b.inputBackedges[k].setValue(arg);
        ins.push_back({base, p});
      }
      hwMod.modifyPorts(ins, {}, {}, {});
    }
    for (auto [p, v] : llvm::zip(b.outputPorts, b.outputValues))
      hwMod.appendOutput(p.name, v);
    if (b.axiMeta) {
      auto *ctx = hwMod.getContext();
      OpBuilder ab(ctx);
      SmallVector<int64_t> argElems(b.axiMeta->argElems.begin(),
                                    b.axiMeta->argElems.end());
      axiBundles.push_back(ab.getDictionaryAttr(
          {ab.getNamedAttr("name", ab.getStringAttr(b.axiMeta->bundle)),
           ab.getNamedAttr("depth", ab.getI64IntegerAttr(b.axiMeta->depth)),
           ab.getNamedAttr("elem_width",
                           ab.getI64IntegerAttr(b.axiMeta->elemWidth)),
           // One entry per ARGUMENT on the bundle, in base-register order:
           // each has its own runtime base, so a testbench places them
           // independently instead of assuming one packed allocation.
           ab.getNamedAttr("arg_elems", ab.getDenseI64ArrayAttr(argElems))}));
    }
  }
  // Publish AXI bundle metadata for the testbench generator (slave depth /
  // element width are elaboration constants it cannot recover from the port
  // face).
  if (!axiBundles.empty())
    hwMod->setAttr("amc.axi_bundles",
                   ArrayAttr::get(hwMod.getContext(), axiBundles));
}

//===----------------------------------------------------------------------===//
// Function lowering (main entry)
//===----------------------------------------------------------------------===//

LogicalResult LoopScheduleToFSMPass::setupFunctionPrelude(
    Block &body, ValueRange funcArgs, OpBuilder &builder, Location loc,
    Value clk, Value rst, ModuleOp enclosingModule,
    llvm::function_ref<bool(Operation *)> isStageOrFrameOp,
    IRMapping &mapping, BackedgeBuilder &funcBB,
    DenseMap<Value, MemPortMapping> &memPortMap,
    SmallVectorImpl<HLMemBackedges> &hlmemBEs,
    loopschedule::HWMemoryLoweringState &memInstState,
    SmallVectorImpl<PortArgInfo> &memrefArgs) {
  // Pass 1: walk the body once, classifying each top-level op:
  //   * skip the return op,
  //   * skip caller-owned scheduling containers (frames / stages — the
  //     `isStageOrFrameOp` predicate distinguishes which kind),
  //   * collect `memref.alloc` for hlmem creation,
  //   * collect `HWMemoryInstanceLoweringInterface` ops for amc lowering,
  //   * clone everything else into the hw.module body via `mapping`.
  SmallVector<memref::AllocOp> localAllocs;
  SmallVector<loopschedule::HWMemoryInstanceLoweringInterface> instanceOps;
  for (auto &op : body) {
    if (isa<loopschedule::LoopScheduleReturnOp>(&op))
      continue;
    if (isStageOrFrameOp(&op))
      continue;
    if (auto allocOp = dyn_cast<memref::AllocOp>(&op)) {
      localAllocs.push_back(allocOp);
      continue;
    }
    if (auto instOp =
            dyn_cast<loopschedule::HWMemoryInstanceLoweringInterface>(&op)) {
      instanceOps.push_back(instOp);
      continue;
    }
    // Function-scope float bitcasts (see emitComputeOp) are identities.
    if (auto bc = dyn_cast<arith::BitcastOp>(&op)) {
      if (Value in = mapping.lookupOrNull(bc.getIn())) {
        mapping.map(bc.getResult(), in);
        continue;
      }
    }
    builder.clone(op, mapping);
  }

  // Pass 2: materialize a `seq.hlmem` for each local memref.alloc, with
  // backedges for addresses, write data, and write enable. The read
  // port's enable is the negation of write enable so a bank with a
  // pending write doesn't also read on the same cycle.
  auto i1 = builder.getI1Type();
  for (auto [i, allocOp] : llvm::enumerate(localAllocs)) {
    auto memType = allocOp.getType();
    auto dataType = memType.getElementType();
    std::string name = "local_mem" + std::to_string(i);
    auto hlmem = seq::HLMemOp::create(builder, loc, clk, rst, name,
                                       memType.getShape(), dataType);

    SmallVector<Backedge> addrBEs;
    SmallVector<Value> addrVals;
    for (Type addrTy : hlmem.getHandle().getType().getAddressTypes()) {
      Backedge be = funcBB.get(addrTy);
      addrBEs.push_back(be);
      addrVals.push_back(Value(be));
    }
    Backedge wrDataBE = funcBB.get(dataType);
    Backedge wrEnBE = funcBB.get(i1);

    Value notWrEn = comb::XorOp::create(
        builder, loc, Value(wrEnBE),
        hw::ConstantOp::create(builder, loc, i1, 1));
    auto readPort = seq::ReadPortOp::create(
        builder, loc, hlmem.getHandle(), ValueRange(addrVals), notWrEn,
        /*latency=*/1);
    seq::WritePortOp::create(builder, loc, hlmem.getHandle(),
                              ValueRange(addrVals), Value(wrDataBE),
                              Value(wrEnBE), /*latency=*/1);

    MemPortMapping mp;
    mp.rdData = readPort.getReadData();
    mp.addrs.assign(getNumAddrPorts(memType), Value());
    mp.wrData = Value();
    mp.wrEn = Value();
    memPortMap[allocOp.getResult()] = mp;

    hlmemBEs.push_back({allocOp.getResult(), std::move(addrBEs), wrDataBE,
                        wrEnBE});
  }

  // Pass 3: lower each amc.instance via the dialect-defined interface.
  // Each instance owns its own hw.instance creation and registers a
  // per-port signal bundle into `memInstState.portMap`.
  for (auto instOp : instanceOps) {
    if (failed(instOp.lowerToHW(builder, memInstState)))
      return failure();
  }

  // The registered ports in a DEFINED order: instance ops in program order,
  // each op's results in result order. `portMap` is keyed by SSA value, so
  // walking it directly would order `memrefArgs` — and with it the FSM's
  // per-port naming and the order the per-step access drives are merged in —
  // by pointer hash, i.e. differently from run to run for the same input.
  // Every registered value is a result of the instance op that registered it,
  // so this traversal is exhaustive.
  SmallVector<Value> orderedPorts;
  for (auto instOp : instanceOps)
    for (Value res : instOp->getResults())
      if (memInstState.portMap.count(res))
        orderedPorts.push_back(res);
  assert(orderedPorts.size() == memInstState.portMap.size() &&
         "a registered port is not a result of any lowered instance op");

  for (Value portValue : orderedPorts) {
    const auto &signals = *memInstState.lookupPort(portValue);
    MemPortMapping mp;
    mp.rdData = signals.rdData;
    mp.addrs.assign(signals.addrs.size(), Value());
    mp.done = signals.done;
    mp.wrDone = signals.wrDone;
    mp.ready = signals.ready;
    mp.holdsRdData = signals.holdsRdData;
    mp.rdIdle = signals.rdIdle;
    mp.wrIdle = signals.wrIdle;
    memPortMap[portValue] = mp;
  }

  // Pass 4: assemble `memrefArgs` in canonical order — function args
  // first, then local allocs, then amc-instance ports — so that down-
  // stream port-list construction (`createHWModule`, etc.) sees a
  // stable mem0/mem1/... naming.
  for (auto arg : funcArgs) {
    if (auto memType = dyn_cast<MemRefType>(arg.getType()))
      memrefArgs.push_back(
          makePortArgInfoFromMemref(arg, memType, /*isLocalMem=*/false));
  }
  for (auto allocOp : localAllocs) {
    memrefArgs.push_back(makePortArgInfoFromMemref(allocOp.getResult(),
                                                    allocOp.getType(),
                                                    /*isLocalMem=*/true));
  }
  for (Value portValue : orderedPorts) {
    const auto &signals = *memInstState.lookupPort(portValue);
    // A control channel registers `done` only (no addresses, no data, no
    // enables): nothing to drive or merge per step, so it must not become
    // a PortArgInfo — the FSM reads its done straight from memPortMap
    // (barrier entries, kind 3).
    if (signals.addrs.empty() && !signals.rdData && !signals.wrData &&
        !signals.wrEn)
      continue;
    PortArgInfo info;
    info.originalArg = portValue;
    info.isAmcPort = true;
    info.latency = signals.latency;
    info.addrWidths.reserve(signals.addrs.size());
    for (Value a : signals.addrs)
      info.addrWidths.push_back(cast<IntegerType>(a.getType()).getWidth());
    info.isRead = signals.rdData != Value();
    info.isWrite = signals.wrEn != Value();
    info.hasReady = signals.ready != Value();
    info.hasDone = signals.done != Value();
    info.hasWrDone = signals.wrDone != Value();
    info.hasRdIdle = signals.rdIdle != Value();
    info.hasWrIdle = signals.wrIdle != Value();
    info.requiresRdEn = signals.rdEn != Value();
    if (info.isRead)
      info.elementType = signals.rdData.getType();
    else if (info.isWrite)
      info.elementType = signals.wrData.getType();
    memrefArgs.push_back(std::move(info));
  }
  return success();
}

void LoopScheduleToFSMPass::resolveFunctionMemoryBackedges(
    OpBuilder &builder, Location loc, Block *hwBody,
    SmallVectorImpl<HLMemBackedges> &hlmemBEs,
    loopschedule::HWMemoryLoweringState &memInstState,
    DenseMap<Value, MemPortMapping> &memPortMap) {
  builder.setInsertionPointToEnd(hwBody);
  auto i1 = builder.getI1Type();
  for (auto &be : hlmemBEs) {
    auto &ports = memPortMap[be.allocResult];
    auto memTy = cast<MemRefType>(be.allocResult.getType());
    auto dataType = memTy.getElementType();
    for (auto [d, beAddr] : llvm::enumerate(be.addrBEs)) {
      auto hlmemAddrTy = cast<IntegerType>(Value(beAddr).getType());
      Value src;
      if (d < ports.addrs.size() && ports.addrs[d])
        src =
            resizeIntTo(builder, loc, ports.addrs[d], hlmemAddrTy.getWidth());
      else
        src = hw::ConstantOp::create(builder, loc, hlmemAddrTy, 0);
      beAddr.setValue(src);
    }
    be.wrDataBE.setValue(ports.wrData
                              ? ports.wrData
                              : hw::ConstantOp::create(builder, loc, dataType,
                                                        0));
    be.wrEnBE.setValue(ports.wrEn
                            ? ports.wrEn
                            : hw::ConstantOp::create(builder, loc, i1, 0));
  }

  for (auto &pb : memInstState.pendingBackedges) {
    auto it = memPortMap.find(pb.portValue);
    Value resolved;
    Type beTy = Value(pb.be).getType();
    auto makeZero = [&]() {
      return hw::ConstantOp::create(builder, loc, beTy, 0);
    };
    auto makeOne = [&]() {
      return hw::ConstantOp::create(builder, loc, beTy, 1);
    };
    using Kind = loopschedule::PortBackedge::Kind;
    switch (pb.kind) {
    case Kind::Addr:
      if (it != memPortMap.end() && pb.addrIdx < it->second.addrs.size() &&
          it->second.addrs[pb.addrIdx])
        resolved =
            resizeIntTo(builder, loc, it->second.addrs[pb.addrIdx],
                        cast<IntegerType>(beTy).getWidth());
      else
        resolved = makeZero();
      break;
    case Kind::RdEn:
      resolved = (it != memPortMap.end() && it->second.rdEn) ? it->second.rdEn
                                                              : makeOne();
      break;
    case Kind::WrData:
      resolved = (it != memPortMap.end() && it->second.wrData)
                      ? it->second.wrData
                      : makeZero();
      break;
    case Kind::WrEn:
      resolved = (it != memPortMap.end() && it->second.wrEn) ? it->second.wrEn
                                                              : makeZero();
      break;
    }
    pb.be.setValue(resolved);
  }
}

LogicalResult LoopScheduleToFSMPass::lowerFunction(loopschedule::LoopScheduleFuncSequentialOp funcOp) {
  auto *ctx = funcOp.getContext();
  auto loc = funcOp.getLoc();
  OpBuilder builder(ctx);

  // Bind a per-function operator-library analysis. The analysis ctor is a
  // no-op when the func has no `oplib.library` attribute; the dispatch
  // helpers will then error on any compute op (the strict contract for
  // the rewritten FSM lowering).
  analysis::OperatorLibraryAnalysis ola(funcOp);
  operatorLibrary = &ola;
  auto unbindLibrary =
      llvm::scope_exit([&] { operatorLibrary = nullptr; });

  // R7 adapter-port refusal (see the member comment): one function-scope
  // scan up front, consulted by every pre-arm eligibility decision below.
  funcHasDynAccess = false;
  funcOp->walk([&](Operation *op) {
    bool dyn = false;
    if (auto l = dyn_cast<loopschedule::LoadInterface>(op))
      dyn = l.isDynamic();
    else if (auto s = dyn_cast<loopschedule::StoreInterface>(op))
      dyn = s.isDynamic();
    if (!dyn)
      return WalkResult::advance();
    funcHasDynAccess = true;
    return WalkResult::interrupt();
  });

  // --- Sequential path (supports nesting) ---

  IRMapping mapping;
  unsigned clkIdx, rstIdx, startIdx;
  auto hwMod = createHWModule(funcOp, builder, mapping, memPortMap, clkIdx,
                              rstIdx, startIdx);
  Block *hwBody = hwMod.getBodyBlock();
  Value clk = hwBody->getArgument(clkIdx);
  Value rst = hwBody->getArgument(rstIdx);
  Value start = hwBody->getArgument(startIdx);

  // Reset the per-hw.module instance-name uniquer.
  instanceUniquer.clear();
  sharedOperators.clear();

  // Resolve the enclosing builtin.module so the operator-library lowering
  // can look up `hw.module.extern` declarations by symbol.
  auto enclosingModule = funcOp->getParentOfType<ModuleOp>();

  builder.setInsertionPointToEnd(hwBody);

  auto i1 = builder.getI1Type();
  BackedgeBuilder funcBB(builder, loc);
  SmallVector<HLMemBackedges> hlmemBEs;
  SymbolTable modSymTab(enclosingModule);
  DenseMap<Value, loopschedule::BramBoundary> bramBoundaries;
  loopschedule::HWMemoryLoweringState memInstState(clk, rst, funcBB, modSymTab,
                                                    bramBoundaries);
  SmallVector<PortArgInfo> memrefArgs;
  if (failed(setupFunctionPrelude(
          funcOp.getBody().front(), funcOp.getArguments(), builder, loc, clk,
          rst, enclosingModule,
          [](Operation *op) {
            return isa<LoopScheduleFrameOp, LoopScheduleSequentialOp,
                       LoopSchedulePipelineOp>(op);
          },
          mapping, funcBB, memPortMap, hlmemBEs, memInstState, memrefArgs)))
    return failure();

  // Collect top-level frames.
  SmallVector<LoopScheduleFrameOp> topFrames;
  for (auto &op : funcOp.getBody().front())
    if (auto frameOp = dyn_cast<LoopScheduleFrameOp>(&op))
      topFrames.push_back(frameOp);

  // --- Multi-frame path ---
  if (topFrames.empty())
    return funcOp.emitError("no top-level frames found");

  unsigned numFrames = topFrames.size();

  // Build a flat list of children: one entry per child op across all frames.
  // Each frame's launch ops are inspected; each launch contains exactly one
  // nested LoopInterface. A frame with multiple launches produces multiple
  // entries sharing the same frameIdx. A leaf frame (no launches) produces
  // one entry with kind=-1.
  struct FrameChild {
    unsigned frameIdx;
    // -1 leaf, 0 sequential, 1 pipeline, 2 call, 3 barrier, 4 dynamic
    // port access (launch-wrapped m_axi load/store in a function frame)
    int kind;
    LoopScheduleSequentialOp seqOp;
    LoopSchedulePipelineOp pipOp;
    LoopScheduleCallOp callOp;
    loopschedule::HWStoreLoweringInterface barrierOp; // kind 3
    Operation *dynOp = nullptr;                       // kind 4
    LoopScheduleLaunchOp launchOp; // non-null for kind != -1
  };
  SmallVector<FrameChild> entries;
  for (unsigned i = 0; i < numFrames; ++i) {
    auto launches = loopschedule::getLaunchOpsInOrder(topFrames[i]);
    if (launches.empty()) {
      FrameChild fc;
      fc.frameIdx = i;
      fc.kind = -1;
      entries.push_back(fc);
      continue;
    }
    for (auto launch : launches) {
      Operation *child = nullptr;
      for (auto &op : launch.getBodyBlock().getOperations()) {
        if (isa<LoopScheduleYieldOp>(op))
          continue;
        child = &op;
        break;
      }
      FrameChild fc;
      fc.frameIdx = i;
      fc.launchOp = launch;
      if (auto seqOp = dyn_cast_or_null<LoopScheduleSequentialOp>(child)) {
        fc.kind = 0;
        fc.seqOp = seqOp;
        entries.push_back(fc);
      } else if (auto pipOp = dyn_cast_or_null<LoopSchedulePipelineOp>(child)) {
        fc.kind = 1;
        fc.pipOp = pipOp;
        entries.push_back(fc);
      } else if (auto callOp = dyn_cast_or_null<LoopScheduleCallOp>(child)) {
        fc.kind = 2;
        fc.callOp = callOp;
        entries.push_back(fc);
      } else if (auto barrier =
                     dyn_cast_or_null<loopschedule::HWStoreLoweringInterface>(
                         child);
                 barrier && isa<loopschedule::StoreInterface>(child) &&
                 cast<loopschedule::StoreInterface>(child).isBarrier()) {
        // A barrier store (amc.control): no child hardware; its "done" is
        // the memory control channel's completion level.
        fc.kind = 3;
        fc.barrierOp = barrier;
        entries.push_back(fc);
      } else if (child && isSeqDynAccess(child)) {
        // A launch-wrapped dynamic port access (m_axi load/store in a
        // function frame, wrapped by the scheduler's func strategy): no
        // child hardware; the entry drives the port with the issue
        // handshake and its WAIT state holds until the completion pulse.
        fc.kind = 4;
        fc.dynOp = child;
        entries.push_back(fc);
      }
    }
  }

  // Build a per-entry kind vector for createFunctionFSM. The FSM sees one
  // state per entry, not per step. Leaf entries whose frame contains no
  // ops at all (await-only frames, e.g. the trailing `frame await` that
  // orders the function terminator after the last launch) become
  // STATELESS (-2): the preceding WAIT already enforced the ordering, so
  // the state would burn a cycle doing nothing. Their awaits still
  // resolve in the entry-processing loop below.
  SmallVector<int> entryKinds;
  for (auto &e : entries) {
    int kind = e.kind;
    if (kind == -1 &&
        topFrames[e.frameIdx].getBodyBlock().getOps<LoopScheduleAtOp>()
            .empty())
      kind = -2;
    entryKinds.push_back(kind);
  }

  // Leaf entries with multi-cycle frames (e.g. two same-port stores the
  // scheduler serialized to `at 0` / `at 1`) hold their FSM state for the
  // frame's latency and get per-cycle gates.
  SmallVector<unsigned> entryLatencies;
  for (auto &e : entries)
    entryLatencies.push_back(
        e.kind < 0 ? computeFrameLatency(topFrames[e.frameIdx]) : 1u);

  // Function-level port contention (same rationale as the sequential-loop
  // body's bodyMultiAccess): count static accesses across ALL top frames so
  // same-port accesses in different frames/cycles get gate-muxed drives.
  llvm::DenseSet<std::pair<Value, unsigned>> funcMultiAccess;
  {
    llvm::DenseMap<std::pair<Value, unsigned>, unsigned> counts;
    // Walk EVERY region of each frame: await-frames keep their post-await
    // work in the `do` region, which getBodyBlock() (the await region)
    // doesn't cover.
    for (auto frameOp : topFrames)
      for (Region &region : frameOp->getRegions())
        for (Block &block : region)
          collectFrameAccessCounts(block, counts);
    for (auto &entry : counts)
      if (entry.second > 1)
        funcMultiAccess.insert(entry.first);
  }

  // Count non-leaf entries.
  unsigned numChildren = 0;
  SmallVector<int> childIndexForEntry(entries.size(), -1);
  for (unsigned i = 0; i < entries.size(); ++i) {
    if (entries[i].kind >= 0) {
      childIndexForEntry[i] = numChildren;
      numChildren++;
    }
  }

  // Per-entry group ids: entries of one frame are CONCURRENT siblings and
  // share one FSM stage (start together, wait together) — EXCEPT calls
  // and barriers. `construct-memory-dependencies` does not model a
  // call's memory effects (nor a control barrier's ordering), so the
  // scheduler may co-frame a call with launches it actually depends on;
  // the historical linear FSM masked that by executing entries in order.
  // Keep that contract: a call/barrier entry is always its own group,
  // sequenced against its frame siblings.
  SmallVector<unsigned> entryGroups;
  {
    unsigned g = 0;
    auto isolated = [&](unsigned i) {
      return entries[i].kind == 2 || entries[i].kind == 3;
    };
    for (unsigned i = 0; i < entries.size(); ++i) {
      if (i > 0 && (entries[i].frameIdx != entries[i - 1].frameIdx ||
                    isolated(i) || isolated(i - 1)))
        ++g;
      entryGroups.push_back(g);
    }
  }

  // Pre-arm eligibility for function-frame inline pipelines (the gap-9
  // inline half at the function level — vadd-class kernels and every
  // flattened static nest). Conservative v1 guards: the pipeline must be
  // its frame's and its group's ONLY entry, all inits compile-time
  // constants (a constant is cloned into the module and cannot be a
  // value that moves on any advance/drain edge), the frame must contain
  // nothing but the launch holder (no other at ops, no dyn accesses —
  // there is no cycle arithmetic at the function level to prove a
  // tighter bound against, so any same-frame coupling refuses), and the
  // pipeline body must read nothing defined in the frame outside its own
  // launch.
  SmallVector<bool> entryPreArm(entries.size(), false);
  for (unsigned ei = 0; ei < entries.size(); ++ei) {
    FrameChild e = entries[ei];
    if (e.kind != 1 || !enablePipelinePreArm || funcHasDynAccess)
      continue;
    bool soloInFrame = llvm::count_if(entries, [&](const FrameChild &o) {
                         return o.frameIdx == e.frameIdx;
                       }) == 1;
    bool soloInGroup =
        llvm::count(entryGroups, entryGroups[ei]) == 1;
    if (!soloInFrame || !soloInGroup)
      continue;
    LoopSchedulePipelineOp pipOp = entries[ei].pipOp;
    bool allInitsConstant = llvm::all_of(pipOp.getInits(), [](Value v) {
      Operation *def = v.getDefiningOp();
      return def && def->hasTrait<mlir::OpTrait::ConstantLike>();
    });
    if (!allInitsConstant)
      continue;
    LoopScheduleFrameOp frameOp = topFrames[e.frameIdx];
    Operation *launchHolder =
        frameOp.getBodyBlock().findAncestorOpInBlock(*pipOp.getOperation());
    bool frameClean = true;
    for (auto atOp : frameOp.getBodyBlock().getOps<LoopScheduleAtOp>())
      if (atOp.getOperation() != launchHolder) {
        // A sibling at that only computes pure zero-latency functions of
        // pre-frame values — the narrowed runtime bound's sign guard is
        // the motivating shape — is combinationally transparent: its
        // values hold in every cycle, including the launch cycle stage 0
        // overlaps under pre-arm, and it touches no port the overlap
        // could contend on. Anything else keeps the refusal.
        bool pure = true;
        for (auto &op : atOp.getBodyBlock()) {
          if (isa<LoopScheduleYieldOp>(&op))
            continue;
          if (!isMemoryEffectFree(&op) ||
              computeOpCycleLatency(&op, operatorLibrary) != 0) {
            pure = false;
            break;
          }
        }
        if (pure)
          for (OpResult res : atOp->getResults())
            if (!isFrameStableValue(res, frameOp, operatorLibrary)) {
              pure = false;
              break;
            }
        if (!pure) {
          frameClean = false;
          break;
        }
      }
    if (frameClean)
      frameOp.getBodyBlock().walk([&](Operation *op) {
        if (isa<LoopScheduleSequentialOp, LoopSchedulePipelineOp>(op))
          return WalkResult::skip(); // the child's own body doesn't count
        bool dyn = false;
        if (auto l = dyn_cast<loopschedule::LoadInterface>(op))
          dyn = l.isDynamic();
        else if (auto s = dyn_cast<loopschedule::StoreInterface>(op))
          dyn = s.isDynamic();
        if (!dyn)
          return WalkResult::advance();
        frameClean = false;
        return WalkResult::interrupt();
      });
    if (frameClean)
      e.launchOp.getBodyBlock().walk([&](Operation *user) {
        for (Value operand : user->getOperands()) {
          Operation *def = operand.getDefiningOp();
          if (!def || !frameOp->isAncestor(def))
            continue; // block arg or pre-frame value: stable
          Operation *defTop =
              frameOp.getBodyBlock().findAncestorOpInBlock(*def);
          if (defTop == launchHolder)
            continue; // moves with the child
          if (isFrameStableValue(operand, frameOp, operatorLibrary))
            continue; // pure comb over pre-frame values: live every cycle
          frameClean = false;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
    entryPreArm[ei] = frameClean && launchHolder;
  }

  // Decide the early-done cut-through: `earlyDoneEntry` is the entry whose
  // completion the module-level done PORT will cut through on, or -1. The
  // FSM's shape does not depend on it (tx_in_flight/ready keep the Moore
  // timing either way — see mooreDoneSignal); it is computed up front only
  // because the entry bookkeeping it needs lives here.
  int earlyDoneEntry = -1;
  {
    int lastEmitted = -1;
    for (int i = (int)entries.size() - 1; i >= 0; --i) {
      if (entryKinds[i] == -2)
        continue;
      lastEmitted = i;
      break;
    }
    bool funcReturnsNothing =
        funcOp.getBody().front().getTerminator()->getNumOperands() == 0;
    bool lastIsSoloChild =
        lastEmitted >= 0 &&
        llvm::count_if(entries, [&](const FrameChild &e) {
          return e.frameIdx == entries[lastEmitted].frameIdx && e.kind >= 0;
        }) == 1;
    auto resultsDead = [](auto results) {
      return llvm::none_of(
          results, [](Value r) { return loopScheduleValueConsumed(r); });
    };
    if (lastEmitted >= 0 && funcReturnsNothing) {
      const FrameChild &last = entries[lastEmitted];
      bool eligible = false;
      switch (last.kind) {
      case 1:
        eligible = lastIsSoloChild;
        break;
      case 0: {
        LoopScheduleSequentialOp seqOp = last.seqOp;
        eligible = lastIsSoloChild && resultsDead(seqOp.getResults());
        break;
      }
      case -1:
        eligible = resultsDead(topFrames[last.frameIdx].getResults());
        break;
      default:
        break;
      }
      if (eligible)
        earlyDoneEntry = lastEmitted;
    }
  }

  // The cycles a frame that launches must last for its own results that later
  // frames read, a multi-cycle operator's beside the launch: the child may be
  // done sooner. Zero when it cannot be (a loop of as many iterations).
  auto cyclesToHold = [&](unsigned ei) -> unsigned {
    FrameChild &entry = entries[ei];
    if (entry.kind < 0)
      return 0;
    LoopScheduleFrameOp frame = topFrames[entry.frameIdx];
    unsigned ready = 0;
    for (auto [result, yielded] :
         llvm::zip(frame.getResults(),
                   frame.getBodyBlock().getTerminator()->getOperands())) {
      auto at = yielded.getDefiningOp<LoopScheduleAtOp>();
      if (isHandleType(result.getType()) || !at ||
          !loopScheduleValueConsumed(result))
        continue;
      Operation *producer = valueProducer(at.getYieldOp().getOperand(
          cast<OpResult>(yielded).getResultNumber()));
      if (producer && at->isAncestor(producer))
        ready = std::max(ready,
                         (unsigned)at.getOffset() +
                             computeOpCycleLatency(producer, operatorLibrary));
    }
    // The launching cycle, and one at least to wait in; a loop's iterations
    // take a cycle each.
    unsigned lasts = entry.kind == 0 ? 1 : 2;
    std::optional<uint64_t> trips;
    if (entry.kind == 0)
      trips = entry.seqOp.getTripCount();
    else if (entry.kind == 1)
      trips = entry.pipOp.getTripCount();
    lasts = std::max<uint64_t>(lasts, trips.value_or(0));
    return ready > lasts ? ready : 0;
  };

  // --- Loop trees and inline plans for sequential entries ---
  // Prefixes are pre-assigned in entry order so kinds 0 and 1 keep the
  // historical loop<N> numbering whichever path lowers them.
  SmallVector<std::string> entryPrefix(entries.size());
  {
    unsigned pfxCounter = 0;
    for (unsigned ei = 0; ei < entries.size(); ++ei)
      if (entries[ei].kind == 0 || entries[ei].kind == 1)
        entryPrefix[ei] = "loop" + std::to_string(pfxCounter++);
  }
  std::vector<LoopNode> entryNodes(entries.size());
  SmallVector<std::unique_ptr<LevelPlan>> entryPlans(entries.size());
  for (unsigned ei = 0; ei < entries.size(); ++ei) {
    if (entries[ei].kind != 0)
      continue;
    unsigned innerCounter = 1;
    buildLoopTree(entries[ei].seqOp, entryNodes[ei], entryPrefix[ei],
                  innerCounter);
    // A sequential entry embeds into the function machine when it is
    // solo in its group (one machine cannot be in two states), its frame
    // waits for nothing else, and it is not explicitly outlined.
    bool soloGroup = llvm::count(entryGroups, entryGroups[ei]) == 1;
    bool forced = entries[ei].seqOp->getParentOfType<
                      loopschedule::LoopScheduleOutlineOp>() != nullptr;
    if (!soloGroup || forced || cyclesToHold(ei)) {
      ++numAutoOutlined;
      LLVM_DEBUG(llvm::dbgs()
                 << "[unified-fsm] outlining " << entryPrefix[ei] << ": "
                 << (forced ? "explicit loopschedule.outline"
                     : soloGroup ? "its frame has slower results"
                                 : "concurrent siblings in one group")
                 << "\n");
      continue;
    }
    auto plan = std::make_unique<LevelPlan>();
    if (failed(planInlineLevel(entryNodes[ei], *plan)))
      return failure();
    entryPlans[ei] = std::move(plan);
  }

  // Create the ONE function machine (embedded levels included).
  std::string funcName = funcOp.getSymName().str();
  std::string fsmName = funcName + "_fsm";
  auto moduleOp = funcOp->getParentOfType<ModuleOp>();
  builder.setInsertionPointToEnd(moduleOp.getBody());
  unsigned numEntryPreArms = llvm::count(entryPreArm, true);
  UnifiedFsmResult ufsm;
  createUnifiedFSM(builder, loc, fsmName, entryKinds, entryLatencies,
                   entryGroups, entryPlans, entryPreArm, ufsm);
  SmallVector<int> &entryCycleOutBase = ufsm.entryCycleOutBase;
  unsigned totalEntryCycleOuts = 0;
  for (unsigned i = 0; i < entries.size(); ++i)
    if (entryCycleOutBase[i] >= 0)
      totalEntryCycleOuts += entryLatencies[i];
  (void)totalEntryCycleOuts;

  // Instantiate function FSM in HW module body.
  builder.setInsertionPointToEnd(hwBody);
  BackedgeBuilder bb(builder, loc);

  // Per-child done backedges (resolved by each child's lowering below).
  SmallVector<Backedge> childDoneBEs;
  for (unsigned i = 0; i < numChildren; ++i)
    childDoneBEs.push_back(bb.get(i1));

  // FSM inputs: start + one combined done per child-launching group. A
  // singleton group feeds its child's done straight through (identical to
  // the historical per-entry FSM). A multi-child group ANDs its members'
  // dones, with a sticky `seen` latch per member so dones that pulse at
  // different times still conjoin; the latches clear on the group's
  // child_start pulse (an FSM output — wired through a backedge resolved
  // after instantiation).
  SmallVector<Value> fsmInputs;
  fsmInputs.push_back(start);
  struct GroupDoneWiring {
    Backedge startPulse;         // resolved to the group's child_start
    unsigned firstChildIdx;      // whose start signal to use
  };
  SmallVector<GroupDoneWiring> groupDoneWirings;
  {
    Value falseC = hw::ConstantOp::create(builder, loc, i1, 0);
    for (unsigned i = 0; i < entries.size();) {
      unsigned groupId = entryGroups[i];
      unsigned frameIdx = entries[i].frameIdx;
      SmallVector<unsigned> cis;
      unsigned j = i;
      for (; j < entries.size() && entryGroups[j] == groupId; ++j)
        if (childIndexForEntry[j] >= 0)
          cis.push_back((unsigned)childIndexForEntry[j]);
      // The entry index of the group's single child member, for the
      // solo-inlined check (its span lives inside the machine, which
      // then takes no done input for the group).
      int soloEi = -1;
      if (cis.size() == 1)
        for (unsigned k = i; k < j; ++k)
          if (childIndexForEntry[k] >= 0)
            soloEi = (int)k;
      unsigned hold = 0;
      for (unsigned k = i; k < j; ++k)
        hold = std::max(hold, cyclesToHold(k));
      // (Concurrent siblings are done with the longest of them.)
      for (unsigned k = i; k < j && hold; ++k)
        if (entries[k].kind >= 0 && !cyclesToHold(k))
          hold = 0;
      if (cis.size() == 1 && soloEi >= 0 && entryPlans[soloEi]) {
        // no machine input: the embedded states ARE the wait
      } else if (cis.size() == 1 && !hold) {
        fsmInputs.push_back(Value(childDoneBEs[cis[0]]));
      } else if (!cis.empty()) {
        auto startBE = bb.get(i1);
        Value notStart =
            comb::createOrFoldNot(builder, loc, Value(startBE));
        Value combined;
        for (unsigned ci : cis) {
          Value done = Value(childDoneBEs[ci]);
          Backedge seenBE = bb.get(i1);
          Value seenOrDone =
              comb::OrOp::create(builder, loc, Value(seenBE), done);
          Value seenNext =
              comb::AndOp::create(builder, loc, seenOrDone, notStart);
          auto seenReg = seq::CompRegOp::create(
              builder, loc, seenNext, clk, rst, falseC,
              builder.getStringAttr("frame" + std::to_string(frameIdx) +
                                    "_done_seen_" + std::to_string(ci)));
          seenBE.setValue(seenReg);
          Value term = comb::OrOp::create(builder, loc, seenReg, done);
          combined = combined
                         ? comb::AndOp::create(builder, loc, combined, term)
                               .getResult()
                         : term;
        }
        if (hold) {
          // Left at the end of cycle `hold - 1` at the soonest (the start is
          // cycle 0): the next frame reads in cycle `hold`.
          Value passed = Value(startBE);
          auto delay = [&](Value v, const Twine &suffix) -> Value {
            return seq::CompRegOp::create(
                builder, loc, v, clk, rst, falseC,
                builder.getStringAttr("frame" + Twine(frameIdx) + suffix));
          };
          for (unsigned c = 1; c < hold; ++c)
            passed = delay(passed, "_results_d" + Twine(c));
          Backedge readyBE = bb.get(i1);
          Value ready =
              comb::OrOp::create(builder, loc, Value(readyBE), passed);
          readyBE.setValue(
              delay(comb::AndOp::create(builder, loc, ready, notStart),
                    "_results_ready"));
          combined = comb::AndOp::create(builder, loc, combined, ready);
        }
        fsmInputs.push_back(combined);
        groupDoneWirings.push_back({startBE, cis[0]});
      }
      i = j;
    }
  }

  // Level machine inputs, pre-order per inlined entry: cond, cond_next,
  // child_done per still-outlined slot, stall — the exact order
  // layoutLevel assigned.
  std::function<void(LevelPlan &)> wireLevel = [&](LevelPlan &plan) {
    plan.wires.emplace(bb.get(i1), bb.get(i1), bb.get(i1), bb.get(i1));
    if (plan.info.entryBypass)
      fsmInputs.push_back(Value(plan.wires->condEntry));
    else
      fsmInputs.push_back(Value(plan.wires->cond));
    fsmInputs.push_back(Value(plan.wires->condNext));
    for (unsigned j = 0; j < plan.info.numWaits; ++j)
      if (!plan.children[j]) {
        plan.wires->childDones.push_back(bb.get(i1));
        fsmInputs.push_back(Value(plan.wires->childDones.back()));
      }
    fsmInputs.push_back(Value(plan.wires->stall));
    for (auto [i, stalls] : llvm::enumerate(plan.slots.inCycleStall))
      for (auto [c, in] : llvm::enumerate(stalls))
        if (in >= 0) {
          plan.wires->cycleStalls.push_back({i, c, bb.get(i1)});
          fsmInputs.push_back(Value(std::get<2>(plan.wires->cycleStalls.back())));
        }
    for (auto &c : plan.children)
      if (c)
        wireLevel(*c);
  };
  for (auto &plan : entryPlans)
    if (plan)
      wireLevel(*plan);

  unsigned numEntries = entries.size();
  unsigned numFuncFsmResults = ufsm.numOutputs;
  unsigned numArms = numEntryPreArms;
  std::function<void(const LevelPlan &)> countArms =
      [&](const LevelPlan &plan) {
        numArms += (unsigned)llvm::count(plan.info.launchPreArm, true);
        for (auto &c : plan.children)
          if (c)
            countArms(*c);
      };
  for (auto &plan : entryPlans)
    if (plan)
      countArms(*plan);
  SmallVector<Type> fsmResultTypes(numFuncFsmResults + numArms, i1);
  auto fsmInst = fsm::HWInstanceOp::create(
      builder, loc, fsmResultTypes,
      builder.getStringAttr(fsmName + "_inst"),
      builder.getAttr<FlatSymbolRefAttr>(fsmName),
      fsmInputs, clk, rst);
  // Per-entry registered issue arms, appended after the base results in
  // entry order.
  SmallVector<Value> funcIssueArms(numEntries, Value());
  for (unsigned ei2 = 0; ei2 < numEntries; ++ei2)
    if (ufsm.entryIssueArmIdx[ei2] >= 0)
      funcIssueArms[ei2] =
          fsmInst.getResult((unsigned)ufsm.entryIssueArmIdx[ei2]);

  // Extract FSM outputs.
  unsigned fsmOutIdx = 0;
  Value doneSignal = fsmInst.getResult(fsmOutIdx++);
  // The REGISTERED Moore done, before the early-done cut-through ORs into
  // `doneSignal`. tx_in_flight clears on THIS, not on the cut-through:
  // the early term carries the child-done chain — for a nested loop a
  // combinational cut across every level's advance edge — and routing it
  // into tx_in_flight's next-state put that whole cone in front of a
  // register that used to see a one-level state decode. Measured on
  // matmul_tiled_n (4-deep nest): WNS -1.011 -> -1.171 ns with the worst
  // path first_iter_reg -> tx_in_flight_reg/D. Clearing on the Moore
  // pulse keeps ready on its historical timing (start lands in IDLE, so
  // DONE needs no start arc) and costs nothing observable: the done PORT
  // still fires early, which is what the testbench and the host see.
  Value mooreDoneSignal = doneSignal;
  SmallVector<Value> childStartSignals(numChildren);
  for (unsigned i = 0; i < numChildren; ++i)
    childStartSignals[i] = fsmInst.getResult(fsmOutIdx++);
  SmallVector<Value> entryRunningSignals(numEntries);
  for (unsigned i = 0; i < numEntries; ++i)
    entryRunningSignals[i] = fsmInst.getResult(fsmOutIdx++);

  // Resolve multi-child groups' seen-latch clear pulses: a group's
  // members all start in the same FSM state, so member 0's child_start
  // is the group's pulse.
  for (auto &w : groupDoneWirings)
    w.startPulse.setValue(childStartSignals[w.firstChildIdx]);

  // Transaction-in-flight bit (also drives `ready` at module output):
  // set on start, cleared on the REGISTERED Moore done (backedge —
  // resolved to mooreDoneSignal, deliberately NOT the early-done OR; see
  // the comment at mooreDoneSignal's definition).
  Backedge funcDoneBE = bb.get(i1);
  Value falseConstIF = hw::ConstantOp::create(builder, loc, i1, 0);
  Backedge inFlightNextBE = bb.get(i1);
  auto inFlightReg = seq::CompRegOp::create(
      builder, loc, Value(inFlightNextBE), clk, rst, falseConstIF,
      builder.getStringAttr("tx_in_flight"));
  Value notFuncDone = comb::createOrFoldNot(builder, loc, Value(funcDoneBE));
  Value holdInFlight =
      comb::AndOp::create(builder, loc, inFlightReg, notFuncDone);
  Value inFlightNext = comb::OrOp::create(builder, loc, start, holdInFlight);
  inFlightNextBE.setValue(inFlightNext);

  // Per-entry issue gates: multi-cycle leaf entries get their dedicated
  // frame_cycle_<i>_<c> outputs; single-cycle entries use entry_running.
  SmallVector<SmallVector<Value>> entryCycleGates(numEntries);
  for (unsigned i = 0; i < numEntries; ++i) {
    if (entryCycleOutBase[i] >= 0) {
      for (unsigned c = 0; c < entryLatencies[i]; ++c)
        entryCycleGates[i].push_back(fsmInst.getResult(
            1 + numChildren + numEntries + entryCycleOutBase[i] + c));
    } else {
      entryCycleGates[i].push_back(entryRunningSignals[i]);
    }
  }

  // Early function done: when the LAST stateful entry completes and the
  // function returns nothing, done cuts through on that completion
  // instead of waiting for the Moore DONE state. ~child_start excludes
  // the launch cycle, where a stale done from the previous invocation
  // may still be high. Per kind:
  //  - kind 1 (pipeline): its done carries the drain/store-tail
  //    margin (asserts at least one cycle after the final store issues).
  //  - kind 0 (sequential): its advance-edge done coincides with the
  //    final store cycle, so the module boundary observes done on the
  //    same posedge the last write commits. Sound only when the loop's
  //    results are dead — the result registers latch on that very edge,
  //    and a consumer would read the pre-latch value (same rule as the
  //    loop module's own early done).
  //  - kind -1 (leaf final frame): the frame's last cycle gate IS the
  //    completion; sound only when the frame's results are dead.
  //  - kind 3 (barrier / flush wait) and kind 4 (dyn port access) are
  //    DELIBERATELY excluded, though both would be sound (a barrier's
  //    done is a live channel-idle level that only rises after the
  //    drain's last response). They occur only in AXI kernels, whose
  //    done is observed through the control slave's ap_done poll at a
  //    ~6-cycle round-trip granularity — the saved cycle is invisible
  //    there, while the netlist change is not: extending the cut to the
  //    flush barrier moved scale_axishared's route-dominated adapter
  //    FIFO path by -0.151 ns (527.7 -> 488.8 MHz, measured), a real
  //    Fmax cost for a cycle nobody can see. Keeping these kinds on the
  //    Moore path keeps every AXI kernel's RTL byte-identical.
  //  - kind 2 (call) keeps the Moore path.
  // Whenever a cut-through exists, the Moore DONE pulse one cycle later
  // is MASKED: done = early | (moore & ~reg(early)). Without the mask
  // done double-pulses, and the generated testbench counts done CYCLES
  // to attribute memory writes to transactions — a double pulse mis-
  // files every transaction after the first in a back-to-back run.
  // Eligibility (earlyDoneEntry) was decided BEFORE the FSM was built —
  // the machine's DONE state accepts start exactly when a cut-through
  // exists. Here the `early` term itself is constructed.
  if (earlyDoneEntry >= 0) {
    Value early;
    if (entries[earlyDoneEntry].kind >= 0) {
      unsigned ci = (unsigned)childIndexForEntry[earlyDoneEntry];
      Value notStart =
          comb::createOrFoldNot(builder, loc, childStartSignals[ci]);
      Value inWait = comb::AndOp::create(
          builder, loc, entryRunningSignals[(unsigned)earlyDoneEntry],
          notStart);
      early = comb::AndOp::create(builder, loc, inWait,
                                  Value(childDoneBEs[ci]));
    } else {
      early = entryCycleGates[earlyDoneEntry].back();
    }
    auto earlyPrev = seq::CompRegOp::create(
        builder, loc, early, clk, rst, falseConstIF,
        builder.getStringAttr("early_done_sent"));
    Value notPrev = comb::createOrFoldNot(builder, loc, earlyPrev);
    Value moore = comb::AndOp::create(builder, loc, doneSignal, notPrev);
    doneSignal = comb::OrOp::create(builder, loc, moore, early);
  }

  // Per-entry memory port mappings. Each starts with shared rdData and
  // (when present) the per-port `done` so an inline-lowered pipeline
  // can build its handshake registers.
  SmallVector<DenseMap<Value, MemPortMapping>> perEntryPorts(numEntries);
  for (unsigned i = 0; i < numEntries; ++i) {
    for (auto &memInfo : memrefArgs) {
      perEntryPorts[i][memInfo.originalArg].rdData =
          memPortMap[memInfo.originalArg].rdData;
      perEntryPorts[i][memInfo.originalArg].done =
          memPortMap[memInfo.originalArg].done;
      perEntryPorts[i][memInfo.originalArg].wrDone =
          memPortMap[memInfo.originalArg].wrDone;
      perEntryPorts[i][memInfo.originalArg].ready =
          memPortMap[memInfo.originalArg].ready;
      perEntryPorts[i][memInfo.originalArg].rdIdle =
          memPortMap[memInfo.originalArg].rdIdle;
      perEntryPorts[i][memInfo.originalArg].wrIdle =
          memPortMap[memInfo.originalArg].wrIdle;
      perEntryPorts[i][memInfo.originalArg].holdsRdData =
          memPortMap[memInfo.originalArg].holdsRdData;
    }
  }

  // Track which entries belong to each frame for pre/post-child op cloning.
  // firstEntryForFrame[f] = index of first entry belonging to frame f.
  // lastEntryForFrame[f]  = index of last entry belonging to frame f.
  SmallVector<unsigned> firstEntryForFrame(numFrames, 0);
  SmallVector<unsigned> lastEntryForFrame(numFrames, 0);
  for (unsigned i = 0; i < numEntries; ++i) {
    unsigned f = entries[i].frameIdx;
    if (i == 0 || entries[i - 1].frameIdx != f)
      firstEntryForFrame[f] = i;
    lastEntryForFrame[f] = i;
  }

  // Map from handle SSA values to the child's output SSA values. Used to
  // resolve `loopschedule.await` ops in later frames.
  DenseMap<Value, SmallVector<Value>> funcHandleValueMap;

  // Helper: for a frame, walk its await region and map await results +
  // body-entry args. Should be called before the frame's body work runs.
  auto processFuncAwaitRegion = [&](LoopScheduleFrameOp frame) {
    for (auto &op : frame.getAwaitBlock().getOperations()) {
      if (auto awaitOp = dyn_cast<LoopScheduleAwaitOp>(&op)) {
        SmallVector<Value> childVals;
        for (Value h : awaitOp.getHandles()) {
          auto it = funcHandleValueMap.find(h);
          if (it != funcHandleValueMap.end())
            for (Value v : it->second)
              childVals.push_back(v);
        }
        // Right-align: see the twin `processAwaitRegion` in the
        // sequential path for the rationale.
        unsigned offset = childVals.size() > awaitOp.getNumResults()
                               ? childVals.size() - awaitOp.getNumResults()
                               : 0;
        for (auto [idx, res] : llvm::enumerate(awaitOp.getResults())) {
          unsigned which =
              awaitOp.getFrom() ? (*awaitOp.getFrom())[idx] : offset + idx;
          if (which < childVals.size())
            mapping.map(res, childVals[which]);
        }
      }
    }
    auto awaitYield = frame.getAwaitYield();
    Block &body = frame.getBodyBlock();
    for (auto [arg, val] :
         llvm::zip(body.getArguments(), awaitYield.getOperands())) {
      if (auto mapped = mapping.lookupOrNull(val))
        mapping.map(arg, mapped);
      else
        mapping.map(arg, val);
    }
  };

  // Helper: lower the non-launch `at` body ops of a frame. Launches are
  // handled per-entry as children; `at` ops that carry real compute coexist
  // with launch-holder ats in the same frame. A launch-holder at is one
  // whose body is just a launch (+ yield); those are skipped entirely.
  // Collected static access drives from `cloneFrameAtBodies`. Each entry's
  // `wrEn` (stores) / `rdEn` (loads) is already gated by the owning
  // frame's 1-cycle header pulse (see caller). After `mergeStepMemPorts`
  // runs — which unconditionally rebuilds every memory's drives from the
  // per-entry maps, clobbering anything driven into `memPortMap` directly
  // — these get priority-composed back in, so a static access coexisting
  // with a launch in the same frame takes priority during its single
  // firing cycle (and leaves the child's drives untouched otherwise).
  SmallVector<std::pair<Value, MemPortMapping>, 0> staticDrives;
  unsigned staticFrameCounter = 0;
  unsigned staticCapCounter = 0;

  auto cloneFrameAtBodies = [&](LoopScheduleFrameOp frame,
                                 Value preGate) -> LogicalResult {
    // Per-offset issue gates: `at k` bodies fire k cycles after the
    // frame's header pulse, matching their scheduled cycle. Two static
    // accesses on the SAME port at different offsets would otherwise
    // both fire on the header cycle and the later one's address mux
    // would shadow the earlier one's read entirely.
    unsigned frameId = staticFrameCounter++;
    SmallVector<Value> offsetGates{preGate};
    auto gateAt = [&](unsigned offset) -> Value {
      while (offsetGates.size() <= offset) {
        Value zero1 =
            hw::ConstantOp::create(builder, loc, builder.getI1Type(), 0);
        auto name = builder.getStringAttr(
            "frame" + std::to_string(frameId) + "_hdr_d" +
            std::to_string(offsetGates.size()));
        offsetGates.push_back(seq::CompRegOp::create(
            builder, loc, offsetGates.back(), clk, rst, zero1, name));
      }
      return offsetGates[offset];
    };

    // A result an operator instance computes is held from the cycle it is
    // ready (as lowerFrameBody's frame_hold): the frame's own ops read it
    // directly in that cycle, chained there, and from its capture after.
    struct Held {
      Value result;
      unsigned ready;
      Value direct, captured;
    };
    SmallVector<Held> held;
    auto readFrom = [&](unsigned cycle) {
      for (auto &h : held)
        mapping.map(h.result, cycle > h.ready ? h.captured : h.direct);
    };

    for (auto atOp : frame.getBodyBlock().getOps<LoopScheduleAtOp>()) {
      bool isLaunchHolder = false;
      for (auto &op : atOp.getBodyBlock()) {
        if (isa<LoopScheduleLaunchOp>(&op)) {
          isLaunchHolder = true;
          break;
        }
      }
      if (isLaunchHolder)
        continue;
      readFrom((unsigned)atOp.getOffset());
      Value atGate = gateAt((unsigned)atOp.getOffset());
      for (auto &op : atOp.getBodyBlock()) {
        if (isa<LoopScheduleYieldOp, LoopScheduleIterArgUpdateOp,
                LoopScheduleLaunchOp>(&op))
          continue;
        // Dynamic-latency accesses need the full issue/completion handshake
        // (SeqDynCtx), which the function-level frame path does not provide.
        // Lowering them as static single-cycle drives silently produces
        // wrong hardware in general (no ready gating, no completion wait,
        // same-cycle clobbering of a shared port). The ONE historically
        // supported shape stays: a posted (`no_wait`) store that is its
        // port's only static access in the function frames — one issue
        // pulse, nothing to wait for, nothing to clobber. Everything else
        // is rejected, matching the explicit error lowerSeqDynAccess raises
        // without a context.
        if (isSeqDynAccess(&op)) {
          auto asStore = dyn_cast<loopschedule::HWStoreLoweringInterface>(&op);
          bool posted = op.hasAttr("no_wait");
          bool multi =
              asStore && funcMultiAccess.contains(
                             {asStore.getMemoryValue(), getBindingPort(&op)});
          if (!asStore || !posted || multi)
            return op.emitError(
                "dynamic memory accesses in function-level frames are not "
                "yet supported by the FSM lowering (only a posted `no_wait` "
                "store that is its port's sole access is allowed); keep the "
                "access inside a loop");
        }
        // Memory ops must flow through the HW store/load interface so
        // their memref operands get rewritten to the memPortMap ports
        // instead of leaking into the cloned output as dangling
        // references to the (about-to-be-erased) func-op's block args.
        // We drive into a temporary MemPortMapping so the static drive
        // survives the later `mergeStepMemPorts` overwrite and can be
        // priority-composed with the merged ports.
        if (auto storeOp =
                dyn_cast<loopschedule::HWStoreLoweringInterface>(&op)) {
          DenseMap<Value, MemPortMapping> localPorts;
          for (auto &memInfo : memrefArgs)
            localPorts[memInfo.originalArg].rdData =
                memPortMap[memInfo.originalArg].rdData;
          if (failed(handleHWStore(storeOp, builder, mapping, atGate,
                                      localPorts)))
            return failure();
          Value target = storeOp.getMemoryValue();
          staticDrives.emplace_back(target, std::move(localPorts[target]));
          continue;
        }
        if (auto loadOp =
                dyn_cast<loopschedule::HWLoadLoweringInterface>(&op)) {
          // Like the store path above: drive into a temporary map and
          // stash, so the addr/rd_en survive the `mergeStepMemPorts`
          // overwrite. The result mapping (load -> rdData wire) is
          // unaffected by the merge and needs the real rdData here.
          DenseMap<Value, MemPortMapping> localPorts;
          unsigned latency = 1;
          for (auto &memInfo : memrefArgs) {
            localPorts[memInfo.originalArg].rdData =
                memPortMap[memInfo.originalArg].rdData;
            if (memInfo.originalArg == loadOp.getMemoryValue())
              latency = std::max(1u, memInfo.latency);
          }
          if (failed(handleHWLoad(loadOp, builder, mapping, localPorts,
                                     atGate)))
            return failure();
          Value target = loadOp.getMemoryValue();
          // The port's rd_data wire only holds this load's data until the
          // port's NEXT read — and another hoisted load may share the
          // port (e.g. two coefficient reads at different frame offsets).
          // Capture the data into a register on its valid cycle and hand
          // consumers a live-cycle bypass, mirroring handleHWLoad's
          // contended-port path inside loops.
          Value rdData = memPortMap[target].rdData;
          Value dataGate = gateAt((unsigned)atOp.getOffset() + latency);
          Value zeroD = createZeroConstant(builder, loc, rdData.getType());
          auto capName = builder.getStringAttr(
              "frame" + std::to_string(frameId) + "_ldcap_" +
              std::to_string(staticCapCounter++));
          Value captured = seq::CompRegClockEnabledOp::create(
              builder, loc, rdData, clk, dataGate, rst, zeroD, capName);
          Value bypass =
              comb::MuxOp::create(builder, loc, dataGate, rdData, captured);
          mapping.map(loadOp.getResult(), bypass);
          staticDrives.emplace_back(target, std::move(localPorts[target]));
          continue;
        }
        // The op's issue gate: an op bound to a shared operator instance
        // (`loopschedule.binding`) joins it, its operands muxed in under
        // the gate, rather than getting an instance of its own. The frame
        // fires each `at` once, so the op needs no clock enable. A
        // multi-cycle op is in flight while the children run, its result
        // held on a delay counting plain cycles (gateAt).
        if (failed(emitComputeOp(
                &op, builder, mapping, enclosingModule, clk, rst,
                /*opCE=*/{}, /*shareGate=*/atGate, /*selectGate=*/{},
                /*outlivesFrame=*/computeOpCycleLatency(
                    &op, operatorLibrary) > 0)))
          return failure();
      }
      // Eagerly map this at-op's external results so later at-ops in the
      // same frame (e.g. a pipeline-launch-holder at a later offset)
      // can resolve any operands that reference them. A result an operator
      // instance computes is held: a pipelined instance moves on, and a
      // shared one goes to its other users.
      auto atYield = atOp.getYieldOp();
      for (auto [res, val] :
           llvm::zip(atOp.getResults(), atYield.getOperands())) {
        if (mapping.lookupOrNull(res))
          continue;
        Value mapped = mapping.lookupOrNull(val);
        if (!mapped)
          continue;
        std::optional<unsigned> latency =
            atResultInstanceLatency(res, operatorLibrary);
        if (!latency || !isa<IntegerType>(mapped.getType())) {
          mapping.map(res, mapped);
          continue;
        }
        unsigned ready = (unsigned)atOp.getOffset() + *latency;
        auto holdName = builder.getStringAttr(
            "frame" + std::to_string(frameId) + "_hold_" +
            std::to_string(staticCapCounter++));
        Value captured = seq::CompRegClockEnabledOp::create(
            builder, loc, mapped, clk, gateAt(ready), rst,
            createZeroConstant(builder, loc, mapped.getType()), holdName);
        held.push_back({res, ready, mapped, captured});
        mapping.map(res, mapped);
      }
    }
    // What the frame launches starts the cycle after its header (the
    // child_start pulse), and later frames later still: they read a result
    // ready in the header cycle from its capture. Read through a bypass,
    // the instance's output would sit on their paths for nothing, and fed
    // back into a shared combinational instance's own operands it is a
    // combinational loop (deriche: 75 ns through one multiply, 32 times).
    // A result ready later may be read by a running child in that very
    // cycle, so it keeps the bypass.
    for (auto &h : held)
      mapping.map(h.result,
                  h.ready == 0 ? h.captured
                               : comb::MuxOp::create(builder, loc,
                                                     gateAt(h.ready), h.direct,
                                                     h.captured));
    return success();
  };

  // Launch-stable roots for the function-level pipelines' bound-cone
  // registration: the scalar inputs as this module sees them.
  llvm::DenseSet<Value> funcLaunchStableRoots;
  for (auto arg : funcOp.getArguments())
    if (!isa<MemRefType>(arg.getType()) && hw::isHWValueType(arg.getType()))
      if (Value m = mapping.lookupOrNull(arg))
        funcLaunchStableRoots.insert(m);

  // Lower each entry.
  for (unsigned ei = 0; ei < numEntries; ++ei) {
    auto &entry = entries[ei];
    unsigned frameIdx = entry.frameIdx;
    builder.setInsertionPointToEnd(hwBody);

    // On first entry of this frame, process its await region (map await
    // results from stashed handle-value map, then forward to body entry
    // args). For non-leaf frames, also clone static `at` body ops that
    // coexist with the launch. Leaf frames defer this to lowerFrameBody
    // below.
    if (ei == firstEntryForFrame[frameIdx]) {
      processFuncAwaitRegion(topFrames[frameIdx]);
      if (entry.kind >= 0) {
        // Static at-body stores need a 1-cycle gate that matches the
        // FRAME_i state (before WAIT_i), so they fire exactly once per
        // frame entry and don't contend with the launched child's
        // memory writes during the rest of frame i. `child_start_i` is
        // exactly that pulse — high only during FRAME_i.
        Value headerGate = childStartSignals[childIndexForEntry[ei]];
        if (failed(cloneFrameAtBodies(topFrames[frameIdx], headerGate)))
          return failure();
      }
    }

    if (entry.kind == 0 && entryPlans[ei]) {
      // EMBEDDED sequential entry: its states live in the function
      // machine; lower its wrapper hardware into this module and feed
      // the entry's done from its exit edge.
      LevelPlan &plan = *entryPlans[ei];
      DenseMap<Value, MemPortMapping> contribution;
      SmallVector<Value> childResultVals, childResultCombs;
      Value span, exitE;
      if (failed(lowerInlineLoopLevel(plan, fsmInst, builder, loc, hwBody,
                                      clk, rst, funcOp, memrefArgs, mapping,
                                      memPortMap, contribution,
                                      childResultVals, childResultCombs,
                                      span, exitE)))
        return failure();
      if (entry.launchOp) {
        if (auto launchAt =
                entry.launchOp->getParentOfType<LoopScheduleAtOp>()) {
          auto atYield = launchAt.getYieldOp();
          for (auto [atRes, yOperand] :
               llvm::zip(launchAt.getResults(), atYield.getOperands())) {
            if (yOperand == entry.launchOp.getHandle())
              funcHandleValueMap[atRes] = childResultVals;
          }
        }
        funcHandleValueMap[entry.launchOp.getHandle()] = childResultVals;
      }
      builder.setInsertionPointToEnd(hwBody);
      Value feed = exitE;
      if (plan.info.entryBypass) {
        // Zero-trip skip: the machine leaves through FRAME_<g>'s skip
        // arm; the done feed must fire on that same edge. The launcher
        // decode is the entry's running gate minus the embedded span.
        Value notSpan = comb::createOrFoldNot(builder, loc, span);
        Value launcher = comb::AndOp::create(
            builder, loc, entryRunningSignals[ei], notSpan);
        Value notCond =
            comb::createOrFoldNot(builder, loc, plan.resolvedCondEntry);
        Value skip = comb::AndOp::create(builder, loc, launcher, notCond);
        feed = comb::OrOp::create(builder, loc, exitE, skip);
      }
      childDoneBEs[childIndexForEntry[ei]].setValue(feed);
      // The level's merged drives are this entry's port contribution.
      for (auto &memInfo : memrefArgs) {
        auto &mp = perEntryPorts[ei][memInfo.originalArg];
        auto &c = contribution[memInfo.originalArg];
        mp.addrs = c.addrs;
        mp.wrData = c.wrData;
        mp.wrEn = c.wrEn;
        mp.rdEn = c.rdEn;
        mp.extraPorts = c.extraPorts;
      }

    } else if (entry.kind == 0) {
      // OUTLINED sequential entry (concurrent siblings or an explicit
      // loopschedule.outline): its own module, behind the registered
      // handshake.
      auto seqOp = entry.seqOp;
      const std::string &prefix = entryPrefix[ei];
      LoopNode &node = entryNodes[ei];
      (void)seqOp;

      hw::HWModuleOp childModule;
      SmallVector<Value> childCaptured;
      if (failed(lowerLoopNodeAsModule(node, builder, loc, funcOp, memrefArgs,
                                       mapping, childModule, childCaptured)))
        return failure();

      // Instantiate child module.
      builder.setInsertionPointToEnd(hwBody);
      SmallVector<Value> childInputs;
      childInputs.push_back(clk);
      childInputs.push_back(rst);
      childInputs.push_back(childStartSignals[childIndexForEntry[ei]]);
      for (Value cap : childCaptured)
        childInputs.push_back(mapping.lookup(cap));
      for (auto &memInfo : memrefArgs) {
        bool hasRdInput = memInfo.isAmcPort ? memInfo.isRead : true;
        if (!hasRdInput)
          continue;
        auto &callerMp = memPortMap[memInfo.originalArg];
        childInputs.push_back(callerMp.rdData);
        for (unsigned k = 1; k < memInfo.numPorts; ++k) {
          if (k - 1 < callerMp.extraPorts.size())
            childInputs.push_back(callerMp.extraPorts[k - 1].rdData);
          else
            childInputs.push_back(hw::ConstantOp::create(
                builder, loc, memInfo.elementType, 0));
        }
      }
      // Mirror the loop module's `mem*_done` input order.
      for (auto &memInfo : memrefArgs) {
        if (!memInfo.isAmcPort || !memInfo.hasDone)
          continue;
        auto &callerMp = memPortMap[memInfo.originalArg];
        Value d = callerMp.done
                      ? callerMp.done
                      : hw::ConstantOp::create(builder, loc,
                                                  builder.getI1Type(), 0);
        childInputs.push_back(d);
      }
      // Mirror the loop module's `mem*_wr_done` input order.
      for (auto &memInfo : memrefArgs) {
        if (!memInfo.isAmcPort || !memInfo.hasWrDone)
          continue;
        auto &callerMp = memPortMap[memInfo.originalArg];
        Value d = callerMp.wrDone
                      ? callerMp.wrDone
                      : hw::ConstantOp::create(builder, loc,
                                                  builder.getI1Type(), 0);
        childInputs.push_back(d);
      }
      // Mirror the loop module's `mem*_ready` input order. A missing
      // caller signal ties acceptance high (no backpressure).
      for (auto &memInfo : memrefArgs) {
        if (!memInfo.isAmcPort || !memInfo.hasReady)
          continue;
        auto &callerMp = memPortMap[memInfo.originalArg];
        Value rdy = callerMp.ready
                        ? callerMp.ready
                        : hw::ConstantOp::create(builder, loc,
                                                    builder.getI1Type(), 1);
        childInputs.push_back(rdy);
      }
      // Mirror the loop module's `mem*_rd_idle` / `mem*_wr_idle` input order. A
      // missing caller signal ties the drain high (fence is a no-op).
      for (auto &memInfo : memrefArgs) {
        if (!memInfo.isAmcPort || !memInfo.hasRdIdle)
          continue;
        auto &callerMp = memPortMap[memInfo.originalArg];
        Value v = callerMp.rdIdle
                      ? callerMp.rdIdle
                      : hw::ConstantOp::create(builder, loc,
                                                  builder.getI1Type(), 1);
        childInputs.push_back(v);
      }
      for (auto &memInfo : memrefArgs) {
        if (!memInfo.isAmcPort || !memInfo.hasWrIdle)
          continue;
        auto &callerMp = memPortMap[memInfo.originalArg];
        Value v = callerMp.wrIdle
                      ? callerMp.wrIdle
                      : hw::ConstantOp::create(builder, loc,
                                                  builder.getI1Type(), 1);
        childInputs.push_back(v);
      }

      auto childInst = hw::InstanceOp::create(
          builder, loc, childModule,
          builder.getStringAttr(prefix + "_inst"),
          childInputs, nullptr);

      // Extract child outputs.
      unsigned outIdx = 0;
      Value childDone = childInst.getResult(outIdx++);
      // OUTLINE BOUNDARY CONTRACT: the done crosses through a register,
      // cleared on the launch pulse so a previous invocation's held done
      // never satisfies the new WAIT.
      {
        builder.setInsertionPointToEnd(hwBody);
        Value zero1b = hw::ConstantOp::create(builder, loc, i1, 0);
        Value notStart = comb::createOrFoldNot(
            builder, loc, childStartSignals[childIndexForEntry[ei]]);
        Value nextV = comb::AndOp::create(builder, loc, childDone, notStart);
        childDone = seq::CompRegOp::create(
            builder, loc, nextV, clk, rst, zero1b,
            builder.getStringAttr(prefix + "_done_reg"));
      }
      childDoneBEs[childIndexForEntry[ei]].setValue(childDone);

      // Map seqOp results.
      SmallVector<Value> childResultVals;
      for (auto result : seqOp.getResults()) {
        Value v = childInst.getResult(outIdx++);
        mapping.map(result, v);
        childResultVals.push_back(v);
      }
      if (entry.launchOp) {
        // Propagate child results through the enclosing at's result(s), so a
        // later frame's await-by-handle (which traces through at→frame yield)
        // can resolve the underlying SSA values.
        if (auto launchAt =
                entry.launchOp->getParentOfType<LoopScheduleAtOp>()) {
          auto atYield = launchAt.getYieldOp();
          for (auto [atRes, yOperand] :
               llvm::zip(launchAt.getResults(), atYield.getOperands())) {
            if (yOperand == entry.launchOp.getHandle())
              funcHandleValueMap[atRes] = childResultVals;
          }
        }
        funcHandleValueMap[entry.launchOp.getHandle()] =
            std::move(childResultVals);
      }

      // Extract child memory outputs into per-entry ports, per-port.
      for (auto &memInfo : memrefArgs) {
        auto &mp = perEntryPorts[ei][memInfo.originalArg];
        auto widths = ArrayRef<unsigned>(memInfo.addrWidths);
        bool emitWrite = memInfo.isAmcPort ? memInfo.isWrite : true;
        for (unsigned port = 0; port < memInfo.numPorts; ++port) {
          PortDrivesRef portsR = portRef(mp, port);
          portsR.addrs->assign(widths.size(), Value());
          for (unsigned d = 0; d < widths.size(); ++d)
            (*portsR.addrs)[d] = childInst.getResult(outIdx++);
          if (memInfo.requiresRdEn)
            *portsR.rdEn = childInst.getResult(outIdx++);
          if (emitWrite) {
            *portsR.wrData = childInst.getResult(outIdx++);
            *portsR.wrEn = childInst.getResult(outIdx++);
          }
          // A child that ties the port's enables off never accesses it: its
          // address and data outputs are don't-cares.
          if (instanceNeverAccesses(
                  childInst, childModule, *portsR.rdEn, *portsR.wrEn,
                  memInfo.requiresRdEn ||
                      (memInfo.isAmcPort && !memInfo.isRead))) {
            portsR.addrs->assign(widths.size(), Value());
            *portsR.wrData = Value();
          }
        }
      }

    } else if (entry.kind == 1) {
      // Pipeline child: lower inline.
      auto pipOp = entry.pipOp;
      const std::string &pipPrefix = entryPrefix[ei];
      Value pipDone;
      if (failed(lowerPipelineChild(pipOp, builder, loc, hwBody, mapping,
                                    clk, rst,
                                    childStartSignals[childIndexForEntry[ei]],
                                    pipPrefix, pipDone,
                                    perEntryPorts[ei], memrefArgs,
                                    entryPreArm[ei],
                                    funcIssueArms[ei],
                                    &funcLaunchStableRoots)))
        return failure();
      childDoneBEs[childIndexForEntry[ei]].setValue(pipDone);

      if (entry.launchOp) {
        SmallVector<Value> pipResults;
        for (Value r : pipOp.getResults())
          if (auto m = mapping.lookupOrNull(r))
            pipResults.push_back(m);
        // Propagate pipeline results through the enclosing at's result(s) so a
        // later frame's await-by-handle resolves through at→frame yield.
        if (auto launchAt =
                entry.launchOp->getParentOfType<LoopScheduleAtOp>()) {
          auto atYield = launchAt.getYieldOp();
          for (auto [atRes, yOperand] :
               llvm::zip(launchAt.getResults(), atYield.getOperands())) {
            if (yOperand == entry.launchOp.getHandle())
              funcHandleValueMap[atRes] = pipResults;
          }
        }
        funcHandleValueMap[entry.launchOp.getHandle()] = std::move(pipResults);
      }

    } else if (entry.kind == 2) {
      // Call: instantiate the already-lowered callee hw.module and wire up
      // the start/done handshake plus memref port pass-through.
      auto callOp = entry.callOp;
      auto calleeName = callOp.getCallee();
      auto *calleeSym = SymbolTable::lookupNearestSymbolFrom(
          funcOp, callOp.getCalleeAttr());
      auto calleeMod = dyn_cast_or_null<hw::HWModuleOp>(calleeSym);
      if (!calleeMod)
        return callOp.emitOpError("callee '")
               << calleeName
               << "' has not been lowered to hw.module yet — callees must "
                  "be ordered before their callers in the module";

      // Build instance inputs in createHWModule's order: per-arg — memref
      // args contribute a rd_data input, scalar args contribute the value
      // itself — then clk, rst, start. Track which caller memref each
      // memref-port row corresponds to for the output-extraction loop.
      builder.setInsertionPointToEnd(hwBody);
      SmallVector<Value> childInputs;
      SmallVector<PortArgInfo> calleeMemInfos;
      SmallVector<Value> calleeMemCallerArgs;
      for (auto operand : callOp.getOperands()) {
        if (auto memType = dyn_cast<MemRefType>(operand.getType())) {
          auto it = memPortMap.find(operand);
          if (it == memPortMap.end())
            return callOp.emitOpError(
                "memref operand has no backing port mapping (must be a "
                "caller memref arg or a local memref.alloc)");
          childInputs.push_back(it->second.rdData);
          calleeMemInfos.push_back(
              makePortArgInfoFromMemref(operand, memType,
                                         /*isLocalMem=*/false));
          calleeMemCallerArgs.push_back(operand);
        } else {
          Value v = mapping.lookupOrNull(operand);
          if (!v)
            v = operand;
          childInputs.push_back(v);
        }
      }
      childInputs.push_back(clk);
      childInputs.push_back(rst);
      childInputs.push_back(childStartSignals[childIndexForEntry[ei]]);

      auto childInst = hw::InstanceOp::create(
          builder, loc, calleeMod,
          builder.getStringAttr((calleeName + "_inst").str()),
          childInputs, nullptr);

      // Consume outputs in createHWModule's order: memref outputs per
      // call-operand (addr_*, rd_en?, wr_data, wr_en), then ready, done,
      // then any call results.
      unsigned outIdx = 0;
      for (auto [memIdx, info] : llvm::enumerate(calleeMemInfos)) {
        Value callerArg = calleeMemCallerArgs[memIdx];
        auto &mp = perEntryPorts[ei][callerArg];
        auto widths = ArrayRef<unsigned>(info.addrWidths);
        mp.addrs.assign(widths.size(), Value());
        for (unsigned d = 0; d < widths.size(); ++d)
          mp.addrs[d] = childInst.getResult(outIdx++);
        if (info.requiresRdEn)
          mp.rdEn = childInst.getResult(outIdx++);
        bool emitWrite = info.isAmcPort ? info.isWrite : true;
        if (emitWrite) {
          mp.wrData = childInst.getResult(outIdx++);
          mp.wrEn = childInst.getResult(outIdx++);
        }
        // A callee that ties the port's enables off never accesses it: its
        // address and data outputs are don't-cares.
        if (instanceNeverAccesses(childInst, calleeMod, mp.rdEn, mp.wrEn,
                                  info.requiresRdEn ||
                                      (info.isAmcPort && !info.isRead))) {
          mp.addrs.assign(widths.size(), Value());
          mp.wrData = Value();
        }
      }
      // ready — unused by the caller FSM today; skip.
      outIdx++;
      Value childDone = childInst.getResult(outIdx++);
      childDoneBEs[childIndexForEntry[ei]].setValue(childDone);

      SmallVector<Value> callResultVals;
      for (auto result : callOp.getResults()) {
        Value v = childInst.getResult(outIdx++);
        mapping.map(result, v);
        callResultVals.push_back(v);
      }
      if (entry.launchOp) {
        if (auto launchAt =
                entry.launchOp->getParentOfType<LoopScheduleAtOp>()) {
          auto atYield = launchAt.getYieldOp();
          for (auto [atRes, yOperand] :
               llvm::zip(launchAt.getResults(), atYield.getOperands())) {
            if (yOperand == entry.launchOp.getHandle())
              funcHandleValueMap[atRes] = callResultVals;
          }
        }
        funcHandleValueMap[entry.launchOp.getHandle()] =
            std::move(callResultVals);
      }

    } else if (entry.kind == 3) {
      // Barrier (e.g. amc.control): no child hardware to instantiate. The
      // FSM's WAIT state samples the control channel's `done` LEVEL live
      // (no latching), so the frame holds exactly until the memory reports
      // completion — for an AXI flush, until no write is outstanding.
      // child_start is unused (the channel's request side is reserved).
      Value ctrlVal = entry.barrierOp.getMemoryValue();
      Value done;
      auto it = memPortMap.find(ctrlVal);
      if (it != memPortMap.end())
        done = it->second.done;
      if (!done)
        done = hw::ConstantOp::create(builder, loc, i1, 1);
      childDoneBEs[childIndexForEntry[ei]].setValue(done);

      // A stream-abort barrier (amc.burst_abort) registers a write-enable
      // backedge on its face — the engine's cancel. Pulse it when this
      // entry starts; an ordinary ctrl barrier registers none, and an
      // unconsumed drive is inert (mergeStepMemPorts connects only
      // registered backedge kinds, gated on this entry's running signal).
      {
        auto pit = perEntryPorts[ei].find(ctrlVal);
        if (pit != perEntryPorts[ei].end()) {
          PortDrivesRef pref =
              portRef(pit->second, getBindingPort(entry.barrierOp));
          if (pref.wrEn && !*pref.wrEn)
            *pref.wrEn = childStartSignals[childIndexForEntry[ei]];
        }
      }

      // The barrier yields no values; resolve its handle to nothing so a
      // downstream await maps cleanly.
      if (entry.launchOp) {
        if (auto launchAt =
                entry.launchOp->getParentOfType<LoopScheduleAtOp>()) {
          auto atYield = launchAt.getYieldOp();
          for (auto [atRes, yOperand] :
               llvm::zip(launchAt.getResults(), atYield.getOperands())) {
            if (yOperand == entry.launchOp.getHandle())
              funcHandleValueMap[atRes] = SmallVector<Value>{};
          }
        }
        funcHandleValueMap[entry.launchOp.getHandle()] = SmallVector<Value>{};
      }

    } else if (entry.kind == 4) {
      // Dynamic port access entry (launch-wrapped m_axi load/store in a
      // function frame). Mirrors lowerSeqDynAccess, with the FSM's WAIT
      // state standing in for the sequential stall machinery: child_start
      // pulses in FRAME_i, the request is held until the port accepts it,
      // and WAIT_i holds the frame until the port's completion pulse is
      // attributed to this access. Drives land in perEntryPorts[ei], so
      // mergeStepMemPorts gates them on this entry's running signal.
      Operation *dop = entry.dynOp;
      auto dLoad = dyn_cast<loopschedule::HWLoadLoweringInterface>(dop);
      auto dStore = dyn_cast<loopschedule::HWStoreLoweringInterface>(dop);
      Value memVal = dLoad ? dLoad.getMemoryValue() : dStore.getMemoryValue();
      unsigned dynPort = getBindingPort(dop);
      auto pit = perEntryPorts[ei].find(memVal);
      if (pit == perEntryPorts[ei].end())
        return dop->emitError("unmapped memory in function-frame dynamic "
                              "access");
      MemPortMapping &mp = pit->second;
      PortDrivesRef pref = portRef(mp, dynPort);

      Value startPulse = childStartSignals[childIndexForEntry[ei]];
      Value active = entryRunningSignals[ei];
      Value zero1 = hw::ConstantOp::create(builder, loc, i1, 0);
      std::string base =
          funcOp.getSymName().str() + "_fdyn" + std::to_string(ei);

      // Request-held latch: the start pulse is one cycle, but the port may
      // not be ready that cycle. Clears when the entry deactivates, so a
      // later kernel invocation starts fresh.
      Backedge wantNextBE = bb.get(i1);
      auto wantReg =
          seq::CompRegOp::create(builder, loc, Value(wantNextBE), clk, rst,
                                 zero1, builder.getStringAttr(base + "_want"));
      Value want =
          comb::OrOp::create(builder, loc, startPulse, Value(wantReg), false);
      wantNextBE.setValue(
          comb::AndOp::create(builder, loc, want, active, false));

      // Accepted latch: one-shot issue.
      Backedge accNextBE = bb.get(i1);
      auto accReg =
          seq::CompRegOp::create(builder, loc, Value(accNextBE), clk, rst,
                                 zero1, builder.getStringAttr(base + "_acc"));
      Value notAcc = comb::createOrFoldNot(builder, loc, accReg);
      Value issue = comb::AndOp::create(builder, loc, want, notAcc, false);
      if (mp.ready)
        issue = comb::AndOp::create(builder, loc, issue, mp.ready, false);
      accNextBE.setValue(comb::AndOp::create(
          builder, loc,
          comb::OrOp::create(builder, loc, accReg, issue, false), active,
          false));

      // Operand resolution: awaited frame results arrive via `mapping`;
      // constants defined at function scope are cloned on demand.
      auto resolve = [&](Value v) -> Value {
        if (auto m = mapping.lookupOrNull(v))
          return m;
        if (auto *def = v.getDefiningOp();
            def && def->hasTrait<OpTrait::ConstantLike>())
          return builder.clone(*def, mapping)->getResult(0);
        return Value();
      };

      SmallVector<unsigned> widths =
          dLoad ? dLoad.getAddrWidths() : dStore.getAddrWidths();
      auto indices = dLoad ? dLoad.getIndices() : dStore.getIndices();
      pref.addrs->resize(widths.size());
      for (auto [d, idx] : llvm::enumerate(indices)) {
        Value a = resolve(idx);
        if (!a)
          return dop->emitError("unresolved address operand in "
                                "function-frame dynamic access");
        (*pref.addrs)[d] = resizeIntTo(builder, loc, a, widths[d]);
      }

      Value done;
      if (dStore) {
        // Data-less dynamic stores (amc.burst_copy: the data plane lives
        // inside the copy engine) drive only the enable.
        if (Value toStore = dStore.getValueToStore()) {
          Value wrData = resolve(toStore);
          if (!wrData)
            return dop->emitError("unresolved store operand in "
                                  "function-frame dynamic access");
          *pref.wrData = wrData;
        }
        *pref.wrEn = issue;
        // rw faces split write completion out; write-only ports report it
        // on `done`.
        done = mp.wrDone ? mp.wrDone : mp.done;
      } else {
        if (dLoad.requiresReadEnable())
          *pref.rdEn = issue;
        done = mp.done;
      }

      // Completion attribution: the FIRST post-issue pulse belongs to this
      // access; the sticky `seen` latch keeps later pulses on the shared
      // port from re-triggering, and clears when the entry deactivates.
      Value childDone;
      Value doneMine;
      if (done) {
        Backedge seenNextBE = bb.get(i1);
        auto seenReg = seq::CompRegOp::create(
            builder, loc, Value(seenNextBE), clk, rst, zero1,
            builder.getStringAttr(base + "_seen"));
        Value notSeen = comb::createOrFoldNot(builder, loc, seenReg);
        doneMine = comb::AndOp::create(
            builder, loc,
            comb::AndOp::create(builder, loc, done, Value(accReg), false),
            notSeen, false);
        Value seenFed =
            comb::OrOp::create(builder, loc, Value(seenReg), doneMine, false);
        seenNextBE.setValue(
            comb::AndOp::create(builder, loc, seenFed, active, false));
        childDone = seenFed;
      } else {
        // No completion signal on this port: treat acceptance as done.
        childDone = accReg;
      }
      childDoneBEs[childIndexForEntry[ei]].setValue(childDone);

      // Loads deliver their data via the launch-handle map; capture on the
      // completion pulse since consumers run in later FSM states.
      SmallVector<Value> resultVals;
      if (dLoad) {
        Value cap = mp.rdData;
        if (mp.rdData && dLoad.requiresReadEnable() &&
            dLoad.getReadLatency() == 0) {
          // FWFT stream pop: the beat is valid ON the pop (issue) cycle and
          // the FIFO head advances right after — capture at issue, which is
          // gated on the port's beat-valid `ready`. The doneMine-timed
          // capture below would latch the NEXT beat (accReg registers one
          // cycle behind the pop); acceptance is completion here.
          cap = seq::CompRegClockEnabledOp::create(
              builder, loc, mp.rdData, clk, issue, rst,
              createZeroConstant(builder, loc, mp.rdData.getType()),
              builder.getStringAttr(base + "_cap"));
        } else if (done && mp.rdData) {
          cap = seq::CompRegClockEnabledOp::create(
              builder, loc, mp.rdData, clk, doneMine, rst,
              createZeroConstant(builder, loc, mp.rdData.getType()),
              builder.getStringAttr(base + "_cap"));
        }
        mapping.map(dLoad->getResult(0), cap);
        resultVals.push_back(cap);
      }
      if (entry.launchOp) {
        if (auto launchAt =
                entry.launchOp->getParentOfType<LoopScheduleAtOp>()) {
          auto atYield = launchAt.getYieldOp();
          for (auto [atRes, yOperand] :
               llvm::zip(launchAt.getResults(), atYield.getOperands())) {
            if (yOperand == entry.launchOp.getHandle())
              funcHandleValueMap[atRes] = resultVals;
          }
        }
        funcHandleValueMap[entry.launchOp.getHandle()] = resultVals;
      }

    } else {
      // Leaf frame: lower body with the entry's per-cycle gates (a
      // single-cycle frame's gate vector is just entry_running; a
      // multi-cycle frame gets the FSM's frame_cycle_<i>_<c> outputs so
      // `at K` bodies issue at their scheduled cycle). Contended ports
      // (multiple static accesses across the function's frames, e.g. two
      // stores to one memory serialized to `at 0`/`at 1`) need the
      // gate-muxed drives — without a SeqPortMuxCtx the later access's
      // addr/data/enable would simply overwrite the earlier one's.
      SeqPortMuxCtx seqMux;
      seqMux.multi = funcMultiAccess;
      for (auto &memInfo : memrefArgs)
        seqMux.registeredMems.insert(memInfo.originalArg);
      seqMux.cycleGates = entryCycleGates[ei];
      seqMux.clk = clk;
      seqMux.rst = rst;
      seqMux.regPrefix = funcOp.getSymName().str() + "_e" + std::to_string(ei);
      SeqPortMuxCtx *seqMuxPtr = seqMux.multi.empty() ? nullptr : &seqMux;
      if (failed(lowerFrameBody(&topFrames[frameIdx].getBodyBlock(), builder,
                                mapping, entryCycleGates[ei],
                                perEntryPorts[ei], enclosingModule, clk,
                                rst, /*seqDyn=*/nullptr, seqMuxPtr)))
        return failure();
    }

    // Register frame results only after the last entry for this frame
    // completes.
    if (ei == lastEntryForFrame[frameIdx]) {
      // Pre-scan memref loads in this frame. Local hlmem reads hold their
      // output (the read enable drops after the frame), so their results
      // map raw. External BRAM ports are always-enabled latency-1 reads:
      // the data for this frame's address is on the wire only during the
      // NEXT FSM state, so their results are captured one state later.
      DenseSet<Value> localLoadResults;
      DenseSet<Value> externalLoadResults;
      topFrames[frameIdx]->walk([&](Operation *op) {
        if (auto loadOp = dyn_cast<LoopScheduleLoadOp>(op)) {
          bool isLocal = false;
          for (auto &memInfo : memrefArgs)
            if (memInfo.originalArg == loadOp.getMemRef() && memInfo.isLocalMem)
              isLocal = true;
          (isLocal ? localLoadResults : externalLoadResults)
              .insert(loadOp.getResult());
        } else if (isa<loopschedule::HWLoadLoweringInterface>(op) &&
                   !isSeqDynAccess(op)) {
          // A memory port (an AMC port) reads like an external BRAM port.
          for (Value result : op->getResults())
            externalLoadResults.insert(result);
        }
      });

      // Forward each at's external results from its yield operands so the
      // frame body yield (whose operands reference at results) resolves.
      // Propagate the load classification through the at-yield forwarding
      // so the frame-result loop below sees it on the yield operands.
      for (auto atOp :
           topFrames[frameIdx].getBodyBlock().getOps<LoopScheduleAtOp>()) {
        auto atYield = atOp.getYieldOp();
        for (auto [res, val] :
             llvm::zip(atOp.getResults(), atYield.getOperands())) {
          if (localLoadResults.count(val))
            localLoadResults.insert(res);
          if (externalLoadResults.count(val))
            externalLoadResults.insert(res);
          if (mapping.lookupOrNull(res))
            continue;
          if (auto m = mapping.lookupOrNull(val))
            mapping.map(res, m);
        }
      }

      auto frameYieldOp = cast<LoopScheduleYieldOp>(
          topFrames[frameIdx].getBodyBlock().getTerminator());
      // First: forward handle-typed frame results to any stashed values so
      // later frames that await on the frame's result can resolve the
      // underlying child's SSA outputs.
      for (auto [frameResult, yOperand] :
           llvm::zip(topFrames[frameIdx].getResults(),
                     frameYieldOp.getOperands())) {
        if (!isHandleType(frameResult.getType()))
          continue;
        auto it = funcHandleValueMap.find(yOperand);
        if (it != funcHandleValueMap.end())
          funcHandleValueMap[frameResult] = it->second;
      }
      Value delayedEntryGate;
      for (auto [frameResult, yOperand] :
           llvm::zip(topFrames[frameIdx].getResults(),
                     frameYieldOp.getOperands())) {
        // Handles have no HW representation; skip entirely.
        if (isHandleType(frameResult.getType()))
          continue;
        Value val = mapping.lookup(yOperand);
        if (localLoadResults.count(yOperand)) {
          // Local hlmem read (latency=1) provides the delay; skip register.
          mapping.map(frameResult, val);
          continue;
        }
        if (entryKinds[ei] == -2) {
          // A stateless frame only hands on what it awaited, which is held
          // where it comes from. It never runs, so a register of its own
          // would never load.
          mapping.map(frameResult, val);
          continue;
        }
        // Multi-cycle leaf frames capture on their LAST cycle gate so
        // results computed in later `at` offsets are latched, not the
        // cycle-0 values.
        Value captureGate = entryCycleGates[ei].back();
        // A result that is ready only after the frame's last cycle is
        // latched in the cycle it is ready, which the next frame may
        // already read it in: it bypasses the register then.
        bool afterFrame = false;
        auto from = yOperand.getDefiningOp<LoopScheduleAtOp>();
        std::optional<unsigned> slow = from ? slowReadOf(yOperand) : std::nullopt;
        if (externalLoadResults.count(yOperand) && !slow) {
          // External BRAM read: the data arrives the state after the
          // address was presented, so delay the capture gate one cycle.
          if (!delayedEntryGate) {
            Value falseVal =
                hw::ConstantOp::create(builder, loc, builder.getI1Type(), 0);
            delayedEntryGate = seq::CompRegOp::create(
                builder, loc, entryRunningSignals[ei], clk, rst, falseVal,
                builder.getStringAttr(funcName + "_frame" +
                                      std::to_string(frameIdx) +
                                      "_capture_gate_delayed"));
          }
          captureGate = delayedEntryGate;
          afterFrame = true;
        } else if (auto at = yOperand.getDefiningOp<LoopScheduleAtOp>()) {
          // An operator result: ready at its issue cycle plus latency.
          Value inner = at.getYieldOp().getOperand(
              cast<OpResult>(yOperand).getResultNumber());
          Operation *producer = valueProducer(inner);
          unsigned lastCycle = entryCycleGates[ei].size() - 1;
          unsigned ready =
              producer && at->isAncestor(producer)
                  ? (unsigned)at.getOffset() +
                        slow.value_or(
                            computeOpCycleLatency(producer, operatorLibrary))
                  : 0;
          for (unsigned c = lastCycle; c < ready; ++c) {
            Value falseVal =
                hw::ConstantOp::create(builder, loc, builder.getI1Type(), 0);
            captureGate = seq::CompRegOp::create(
                builder, loc, captureGate, clk, rst, falseVal,
                builder.getStringAttr(
                    funcName + "_frame" + std::to_string(frameIdx) +
                    "_result_" + std::to_string(frameResult.getResultNumber()) +
                    "_ready_d" + std::to_string(c + 1 - lastCycle)));
            afterFrame = true;
          }
        }
        auto regName = builder.getStringAttr(
            funcName + "_frame" + std::to_string(frameIdx) + "_result_" +
            std::to_string(frameResult.getResultNumber()));
        Value resetVal = createZeroConstant(builder, loc, val.getType());
        Value reg = seq::CompRegClockEnabledOp::create(
            builder, loc, val, clk, captureGate, rst, resetVal, regName);
        if (afterFrame)
          reg = comb::MuxOp::create(builder, loc, captureGate, val, reg);
        mapping.map(frameResult, reg);
      }
    }
  }

  // Merge per-entry memory ports.
  builder.setInsertionPointToEnd(hwBody);
  DenseMap<Value, MemPortMapping> mergedMemPorts;
  for (auto &memInfo : memrefArgs)
    mergedMemPorts[memInfo.originalArg].rdData =
        memPortMap[memInfo.originalArg].rdData;
  mergeStepMemPorts(builder, loc, clk, rst, perEntryPorts, entryRunningSignals,
                    memrefArgs, mergedMemPorts, entryGroups);

  // Priority-compose the static at-body access drives (collected by
  // `cloneFrameAtBodies`) over the merged entry drives. Each static
  // drive's wrEn (stores) / rdEn (loads) is already gated by its owning
  // frame's header pulse, so the static access fires during that one
  // cycle and the child's drives take over for the rest of the frame.
  for (auto &[memVal, staticMp] : staticDrives) {
    auto &merged = mergedMemPorts[memVal];
    Value sGate = staticMp.wrEn ? staticMp.wrEn : staticMp.rdEn;
    if (!sGate)
      continue;
    assertOneAccessor(builder, loc, clk, rst, sGate,
                      anyEnable(builder, loc, merged.rdEn, merged.wrEn));
    if (staticMp.wrEn) {
      if (merged.wrEn)
        merged.wrEn = comb::OrOp::create(builder, loc, sGate, merged.wrEn);
      else
        merged.wrEn = sGate;
    }
    if (staticMp.rdEn) {
      if (merged.rdEn)
        merged.rdEn =
            comb::OrOp::create(builder, loc, staticMp.rdEn, merged.rdEn);
      else
        merged.rdEn = staticMp.rdEn;
    }
    if (staticMp.wrData) {
      if (merged.wrData)
        merged.wrData = comb::MuxOp::create(builder, loc, sGate,
                                              staticMp.wrData, merged.wrData);
      else
        merged.wrData = staticMp.wrData;
    }
    for (auto [d, sAddr] : llvm::enumerate(staticMp.addrs)) {
      if (!sAddr)
        continue;
      if (d >= merged.addrs.size())
        merged.addrs.resize(d + 1);
      if (merged.addrs[d])
        merged.addrs[d] = comb::MuxOp::create(builder, loc, sGate, sAddr,
                                                merged.addrs[d]);
      else
        merged.addrs[d] = sAddr;
    }
  }

  // Copy merged ports to function-level memPortMap. `rdEn` propagates for
  // every port that declares one: amc ports need it so the stall-aware
  // gate built in `lowerPipelineChild` from the per-port `done` handshake
  // reaches the amc.instance's rd_en backedge, and external memref ports
  // need it for the BRAM-port hold contract (without it the module output
  // ties rd_en low and the external memory never updates its read
  // register).
  for (auto &memInfo : memrefArgs) {
    memPortMap[memInfo.originalArg].addrs =
        mergedMemPorts[memInfo.originalArg].addrs;
    memPortMap[memInfo.originalArg].wrData =
        mergedMemPorts[memInfo.originalArg].wrData;
    memPortMap[memInfo.originalArg].wrEn =
        mergedMemPorts[memInfo.originalArg].wrEn;
    if (memInfo.requiresRdEn)
      memPortMap[memInfo.originalArg].rdEn =
          mergedMemPorts[memInfo.originalArg].rdEn;
  }

  // Resolve hlmem + amc.instance backedges left dangling by the prelude.
  resolveFunctionMemoryBackedges(builder, loc, hwBody, hlmemBEs, memInstState,
                                  memPortMap);

  // Build hw.output. `ready` = "no transaction in flight" — the sticky
  // bit built next to the FSM instance (set on start, cleared on done);
  // its done backedge resolves against the final (early-done-OR'd)
  // signal here.
  builder.setInsertionPointToEnd(hwBody);
  funcDoneBE.setValue(mooreDoneSignal);
  Value readySignal = comb::createOrFoldNot(builder, loc, inFlightReg);

  buildHWOutput(funcOp, builder, loc, hwBody, mapping, memPortMap, readySignal,
                doneSignal);
  appendBramBoundaries(hwMod, bramBoundaries);

  funcOp.erase();
  return success();
}

//===----------------------------------------------------------------------===//
// Function pipeline lowering (Phase 1: single-transaction, straight-line)
//===----------------------------------------------------------------------===//
//
// Lowers a `loopschedule.func_pipeline` to an `hw.module` whose internals
// are pipelined. Phase 1 restrictions:
//   - No nested loops in the body (enforced by SCFToLoopSchedule).
//   - No iter args (function pipelines don't loop back).
//   - No condition value (always-true; pipeline runs to completion).
//   - No dynamic-latency ops (no launch/expect handling).
//
// The hw.module presents the same start/done handshake as the sequential
// path so callers can ignore the difference. `done` pulses once when the
// last stage's CE fires for the (single) transaction. To support multi-
// transaction streaming the active register would need to track in-flight
// count instead of a single bit; that's Phase 2.
LogicalResult LoopScheduleToFSMPass::lowerFunction(
    loopschedule::LoopScheduleFuncPipelineOp funcOp) {
  auto *ctx = funcOp.getContext();
  auto loc = funcOp.getLoc();
  OpBuilder builder(ctx);

  analysis::OperatorLibraryAnalysis ola(funcOp);
  operatorLibrary = &ola;
  auto unbindLibrary =
      llvm::scope_exit([&] { operatorLibrary = nullptr; });

  IRMapping mapping;
  unsigned clkIdx, rstIdx, startIdx;
  auto hwMod = createHWModule(funcOp, builder, mapping, memPortMap, clkIdx,
                              rstIdx, startIdx);
  Block *hwBody = hwMod.getBodyBlock();
  Value clk = hwBody->getArgument(clkIdx);
  Value rst = hwBody->getArgument(rstIdx);
  Value start = hwBody->getArgument(startIdx);

  instanceUniquer.clear();
  sharedOperators.clear();
  auto enclosingModule = funcOp->getParentOfType<ModuleOp>();
  builder.setInsertionPointToEnd(hwBody);

  // --- Prelude: clone non-stage ops, set up local hlmems + amc instances ---
  auto i1 = builder.getI1Type();
  BackedgeBuilder funcBB(builder, loc);
  SmallVector<HLMemBackedges> hlmemBEs;
  SymbolTable modSymTab(enclosingModule);
  DenseMap<Value, loopschedule::BramBoundary> bramBoundaries;
  loopschedule::HWMemoryLoweringState memInstState(clk, rst, funcBB, modSymTab,
                                                    bramBoundaries);
  SmallVector<PortArgInfo> memrefArgs;
  if (failed(setupFunctionPrelude(
          funcOp.getBody().front(), funcOp.getArguments(), builder, loc, clk,
          rst, enclosingModule,
          [](Operation *op) { return isa<LoopScheduleAtOp>(op); }, mapping,
          funcBB, memPortMap, hlmemBEs, memInstState, memrefArgs)))
    return failure();

  // --- Collect stages ---
  SmallVector<LoopScheduleAtOp> stages;
  for (auto &op : funcOp.getBody().front())
    if (auto stageOp = dyn_cast<LoopScheduleAtOp>(&op))
      stages.push_back(stageOp);

  // No stages: degenerate case (constant return). Pipe start through to done
  // by one register cycle so the handshake still has a stable shape. Ready
  // is always high — there's no internal delay to back-pressure on.
  if (stages.empty()) {
    builder.setInsertionPointToEnd(hwBody);
    Value zero = hw::ConstantOp::create(builder, loc, i1, 0);
    Value oneReady =
        hw::ConstantOp::create(builder, loc, i1, 1);
    auto doneReg = seq::CompRegOp::create(
        builder, loc, start, clk, rst, zero,
        builder.getStringAttr("pipe_done"));
    buildHWOutput(funcOp, builder, loc, hwBody, mapping, memPortMap, oneReady,
                  doneReg);
    funcOp.erase();
    return success();
  }

  // --- Pipeline machinery ---
  builder.setInsertionPointToEnd(hwBody);
  Value falseConst = hw::ConstantOp::create(builder, loc, i1, 0);

  BackedgeBuilder bb(builder, loc);

  // Phase 2 multi-transaction streaming. A modulo-II counter tracks the
  // II window; caller may assert `start` whenever `ready = (counter == 0)`.
  // The counter is *not* free-running — it sits at 0 until a start is
  // accepted, then runs 0 → 1 → ... → II-1 → 0, after which the next
  // start can fire. This way the existing single-shot testbench (which
  // doesn't yet honor `ready`) still works for II ≥ 1, and a later
  // multi-transaction testbench just needs to wait for `ready` between
  // start pulses.
  uint64_t II = funcOp.getII();
  Value readySignal;
  Value ceGen;
  if (II <= 1) {
    readySignal = hw::ConstantOp::create(builder, loc, i1, 1);
    ceGen = start;
  } else {
    unsigned counterWidth = llvm::Log2_64_Ceil(II);
    Type counterType = IntegerType::get(ctx, counterWidth);
    Value cZero = hw::ConstantOp::create(builder, loc, counterType, 0);
    Value cOne = hw::ConstantOp::create(builder, loc, counterType, 1);
    Value cIIMinusOne =
        hw::ConstantOp::create(builder, loc, counterType, II - 1);

    Backedge counterBE = bb.get(counterType);
    auto counterReg = seq::CompRegOp::create(
        builder, loc, Value(counterBE), clk, rst, cZero,
        builder.getStringAttr("pipe_ii_counter"));

    Value isZero = comb::ICmpOp::create(
        builder, loc, comb::ICmpPredicate::eq, counterReg, cZero);
    Value counterPlusOne =
        comb::AddOp::create(builder, loc, counterReg, cOne);
    Value atMax = comb::ICmpOp::create(
        builder, loc, comb::ICmpPredicate::eq, counterReg, cIIMinusOne);
    Value wrapped =
        comb::MuxOp::create(builder, loc, atMax, cZero, counterPlusOne);

    // Advance only when not idle, OR when accepting a new start.
    Value advanceFromIdle =
        comb::AndOp::create(builder, loc, isZero, start);
    Value advancingMidWindow =
        comb::createOrFoldNot(builder, loc, isZero);
    Value advancing =
        comb::OrOp::create(builder, loc, advanceFromIdle, advancingMidWindow);
    Value counterNext =
        comb::MuxOp::create(builder, loc, advancing, wrapped, cZero);
    counterBE.setValue(counterNext);

    readySignal = isZero;
    ceGen = advanceFromIdle; // = start & ready
  }

  // Stage CE per absolute offset. Stages may live at sparse offsets (0, 1,
  // 4, ...) when multi-cycle ops cause the scheduler to skip cycles. Build
  // a shift register of length `maxOffset + 1` and tap each stage by its
  // own offset; otherwise an N-stage chain would fire the Nth tap on cycle
  // N rather than cycle stages[N].offset.
  unsigned maxOffset = 0;
  for (auto stage : stages)
    maxOffset = std::max(maxOffset, (unsigned)stage.getOffset());

  SmallVector<Value> ceShift(maxOffset + 1);
  ceShift[0] = ceGen;
  for (unsigned i = 1; i <= maxOffset; ++i) {
    auto ceName = builder.getStringAttr(
        "pipe_ce_off_" + std::to_string(i));
    ceShift[i] = seq::CompRegOp::create(
        builder, loc, ceShift[i - 1], clk, rst, falseConst, ceName);
  }

  SmallVector<Value> stageCE(stages.size());
  for (auto [i, stage] : llvm::enumerate(stages))
    stageCE[i] = ceShift[(unsigned)stage.getOffset()];

  // Per-stage memory port mappings.
  SmallVector<DenseMap<Value, MemPortMapping>> perStagePorts(stages.size());
  for (unsigned s = 0; s < stages.size(); ++s)
    for (auto &entry : memPortMap)
      perStagePorts[s][entry.first].rdData = entry.second.rdData;

  // Cross-stage delay registers — see CrossStageValueResolver above.
  CrossStageValueResolver delayResolver(
      builder, loc, hwBody, clk, rst, stages, stageCE, mapping,
      operatorLibrary, "pipe");

  // --- Stage emission: clone ops, build cross-stage registers ---
  for (auto [stageIdx, stageOp] : llvm::enumerate(stages)) {
    Block &body = stageOp.getBodyBlock();
    builder.setInsertionPointToEnd(hwBody);

    DenseSet<Value> localLoadResults;

    for (auto &op : body.getOperations()) {
      if (isa<LoopScheduleYieldOp>(&op))
        continue;

      SmallVector<std::pair<Value, Value>> savedMappings;
      for (Value operand : op.getOperands()) {
        Value delayed = delayResolver.resolveForStage(operand, stageIdx);
        if (!delayed)
          continue;
        Value current = mapping.lookup(operand);
        if (delayed != current) {
          savedMappings.emplace_back(operand, current);
          mapping.map(operand, delayed);
        }
      }

      std::function<LogicalResult(Operation *, Value)> processOp =
          [&](Operation *inner, Value gate) -> LogicalResult {
        if (isa<LoopScheduleYieldOp>(inner))
          return success();
        if (auto ifOp = dyn_cast<LoopScheduleIfOp>(inner)) {
          Value cond = mapping.lookup(ifOp.getCond());
          Value innerGate =
              comb::AndOp::create(builder, loc, gate, cond);
          for (auto &nested : ifOp.getBody().front()) {
            if (auto yieldOp = dyn_cast<LoopScheduleYieldOp>(&nested)) {
              for (auto [res, val] :
                   llvm::zip(ifOp.getResults(), yieldOp.getOperands())) {
                mapping.map(res, mapping.lookup(val));
                // What an `if` yields of a read is the read's data still,
                // and comes when that does.
                if (localLoadResults.count(val))
                  localLoadResults.insert(res);
              }
              continue;
            }
            if (failed(processOp(&nested, innerGate)))
              return failure();
          }
          return success();
        }
        if (auto storeOp = dyn_cast<HWStoreLoweringInterface>(inner))
          return handleHWStore(storeOp, builder, mapping, gate,
                               perStagePorts[stageIdx]);
        if (auto loadOp = dyn_cast<HWLoadLoweringInterface>(inner)) {
          // Every memref-backed load is a latency-1 registered read:
          // local hlmems by construction, and external ports by the
          // BRAM-port contract (the external memory's output register
          // provides the 1-cycle delay, so no stage register is added).
          if (auto ls = dyn_cast<LoopScheduleLoadOp>(inner))
            localLoadResults.insert(ls.getResult());
          if (loadOp.requiresReadEnable() && loadOp.getReadLatency() > 0)
            localLoadResults.insert(loadOp.getResult());
          return handleHWLoad(loadOp, builder, mapping,
                              perStagePorts[stageIdx], gate);
        }
        return emitComputeOp(inner, builder, mapping, enclosingModule, clk,
                             rst, /*opCE=*/{}, /*shareGate=*/gate);
      };

      LogicalResult opResult = processOp(&op, stageCE[stageIdx]);
      for (auto &sm : savedMappings)
        mapping.map(sm.first, sm.second);
      if (failed(opResult))
        return failure();
    }

    auto regOp = cast<LoopScheduleYieldOp>(body.getTerminator());
    for (auto [regIdx, val] : llvm::enumerate(regOp.getOperands())) {
      Value delayed = delayResolver.resolveForStage(val, stageIdx);
      Value mappedVal = delayed ? delayed : mapping.lookup(val);

      if (localLoadResults.count(val)) {
        mapping.map(stageOp.getResult(regIdx), mappedVal);
        continue;
      }
      if (stageValueCycleLatency(val, stageOp, operatorLibrary) > 0) {
        mapping.map(stageOp.getResult(regIdx), mappedVal);
        continue;
      }

      Value resetVal = createZeroConstant(builder, loc, mappedVal.getType());
      auto regName = builder.getStringAttr(
          "pipe_s" + std::to_string(stageIdx) + "_r" +
          std::to_string(regIdx));
      Value reg = seq::CompRegClockEnabledOp::create(
          builder, loc, mappedVal, clk, stageCE[stageIdx], rst, resetVal,
          regName);
      mapping.map(stageOp.getResult(regIdx), reg);
    }
  }

  builder.setInsertionPointToEnd(hwBody);

  muxStageMemPorts(builder, loc, clk, rst, perStagePorts, stageCE, memPortMap);

  // Done. The last stage's CE pulses on the same cycle as the last store
  // commits (writes are non-blocking and only visible the following cycle),
  // so the testbench would observe pre-write memory if we exposed the raw
  // CE. Register `done` for one extra cycle so consumers see it after all
  // writes have settled — same trick the loop-pipeline path uses.
  Value doneSignal = seq::CompRegOp::create(
      builder, loc, stageCE.back(), clk, rst, falseConst,
      builder.getStringAttr("pipe_done"));

  // Resolve hlmem + amc.instance backedges left dangling by the prelude.
  resolveFunctionMemoryBackedges(builder, loc, hwBody, hlmemBEs, memInstState,
                                  memPortMap);

  builder.setInsertionPointToEnd(hwBody);
  buildHWOutput(funcOp, builder, loc, hwBody, mapping, memPortMap, readySignal,
                doneSignal);
  appendBramBoundaries(hwMod, bramBoundaries);

  funcOp.erase();
  return success();
}

//===----------------------------------------------------------------------===//
// Pass entry point
//===----------------------------------------------------------------------===//

/// Rewrite returned memref.alloc values into plain function arguments so they
/// appear as regular mem<i> testbench ports instead of becoming internal
/// seq.hlmem instances. The testbench harness (and the Allo Python driver)
/// discovers output memories by their port index, so returned allocs must sit
/// alongside the input memref args in the final hw.module port list.
template <typename FuncOpT>
static void hoistReturnedAllocsToArgs(FuncOpT funcOp) {
  if (funcOp.getBody().empty())
    return;
  auto *block = &funcOp.getBody().front();
  auto returnOp = dyn_cast<loopschedule::LoopScheduleReturnOp>(block->getTerminator());
  if (!returnOp)
    return;
  // Collect returned memref allocs and their operand indices.
  SmallVector<memref::AllocOp> hoisted;
  SmallVector<unsigned> droppedReturnIdxs;
  for (auto [idx, retVal] : llvm::enumerate(returnOp.getOperands())) {
    if (!isa<MemRefType>(retVal.getType()))
      continue;
    auto allocOp = retVal.template getDefiningOp<memref::AllocOp>();
    if (!allocOp)
      continue;
    hoisted.push_back(allocOp);
    droppedReturnIdxs.push_back(idx);
  }
  if (hoisted.empty())
    return;
  // Append a new block argument for each hoisted alloc, replace uses, and
  // erase the alloc.
  auto funcType = funcOp.getFunctionType();
  SmallVector<Type> newInputs(funcType.getInputs().begin(),
                              funcType.getInputs().end());
  for (auto allocOp : hoisted) {
    Type memTy = allocOp.getType();
    newInputs.push_back(memTy);
    auto newArg = block->addArgument(memTy, allocOp.getLoc());
    allocOp.getResult().replaceAllUsesWith(newArg);
    allocOp.erase();
  }
  // Drop returned operands (in descending order so indices stay valid).
  SmallVector<Value> newReturnOperands(returnOp.getOperands().begin(),
                                       returnOp.getOperands().end());
  for (int i = (int)droppedReturnIdxs.size() - 1; i >= 0; --i)
    newReturnOperands.erase(newReturnOperands.begin() + droppedReturnIdxs[i]);
  OpBuilder b(returnOp);
  auto newReturn = loopschedule::LoopScheduleReturnOp::create(b, returnOp.getLoc(),
                                            newReturnOperands);
  (void)newReturn;
  returnOp.erase();
  // Update the function type.
  SmallVector<Type> newResults(funcType.getResults().begin(),
                               funcType.getResults().end());
  for (int i = (int)droppedReturnIdxs.size() - 1; i >= 0; --i)
    newResults.erase(newResults.begin() + droppedReturnIdxs[i]);
  funcOp.setType(
      FunctionType::get(funcOp.getContext(), newInputs, newResults));
}

/// Flatten multi-dim memref arguments (and local allocs) to 1-D so that the
/// hw.module / testbench contract only ever deals with a single `mem<i>_addr`
/// port. Upstream `flatten-memref` only knows about memref.load/store, not
/// loopschedule.load/store, so we do the rewrite here where we have full
/// ownership of the operations that actually touch the memref.
template <typename FuncOpT>
static LogicalResult flattenMultiDimMemrefs(FuncOpT funcOp) {
  if (funcOp.getBody().empty())
    return success();
  auto *block = &funcOp.getBody().front();
  auto *ctx = funcOp.getContext();

  SmallVector<Value> toFlatten;
  for (auto arg : block->getArguments()) {
    if (auto mt = dyn_cast<MemRefType>(arg.getType()))
      if (mt.getRank() > 1)
        toFlatten.push_back(arg);
  }
  funcOp.walk([&](memref::AllocOp allocOp) {
    auto mt = allocOp.getType();
    if (mt.getRank() > 1)
      toFlatten.push_back(allocOp.getResult());
  });
  if (toFlatten.empty())
    return success();

  auto linearize = [&](OpBuilder &b, Location loc, ValueRange indices,
                       ArrayRef<int64_t> shape) -> Value {
    int64_t total = 1;
    for (auto d : shape)
      total *= d;
    unsigned bits =
        std::max<unsigned>(1, llvm::Log2_64_Ceil(std::max<int64_t>(total, 2)));
    Type idxType = IntegerType::get(ctx, bits);
    Value acc =
        arith::ConstantOp::create(b, loc, b.getIntegerAttr(idxType, 0));
    for (size_t i = 0; i < indices.size(); ++i) {
      int64_t tail = 1;
      for (size_t j = i + 1; j < shape.size(); ++j)
        tail *= shape[j];
      Value idx = indices[i];
      auto idxTy = cast<IntegerType>(idx.getType());
      if (idxTy.getWidth() < bits)
        idx = arith::ExtUIOp::create(b, loc, idxType, idx);
      else if (idxTy.getWidth() > bits)
        idx = arith::TruncIOp::create(b, loc, idxType, idx);
      if (tail > 1) {
        Value tailConst = arith::ConstantOp::create(
            b, loc, b.getIntegerAttr(idxType, tail));
        idx = arith::MulIOp::create(b, loc, idx, tailConst);
      }
      acc = arith::AddIOp::create(b, loc, acc, idx);
    }
    return acc;
  };

  for (Value v : toFlatten) {
    auto oldType = cast<MemRefType>(v.getType());
    auto shape = oldType.getShape();
    int64_t total = 1;
    for (auto d : shape) {
      if (d == ShapedType::kDynamic)
        return funcOp.emitError(
            "cannot flatten memref with dynamic shape for FSM backend");
      total *= d;
    }
    auto newType = MemRefType::get({total}, oldType.getElementType());

    SmallVector<Operation *> users(v.getUsers().begin(), v.getUsers().end());
    v.setType(newType);
    for (auto *user : users) {
      OpBuilder b(user);
      if (auto loadOp = dyn_cast<LoopScheduleLoadOp>(user)) {
        Value linear = linearize(b, loadOp.getLoc(), loadOp.getIndices(), shape);
        auto newLoad = LoopScheduleLoadOp::create(
            b, loadOp.getLoc(), oldType.getElementType(), v,
            ValueRange{linear});
        loadOp.getResult().replaceAllUsesWith(newLoad.getResult());
        loadOp.erase();
      } else if (auto storeOp = dyn_cast<LoopScheduleStoreOp>(user)) {
        Value linear =
            linearize(b, storeOp.getLoc(), storeOp.getIndices(), shape);
        LoopScheduleStoreOp::create(b, storeOp.getLoc(),
                                    storeOp.getValueToStore(), v,
                                    ValueRange{linear});
        storeOp.erase();
      } else {
        return user->emitError(
            "unsupported user of multi-dim memref during FSM flatten");
      }
    }
  }

  // Update the function signature: any block args we retyped need to be
  // reflected in the function type.
  SmallVector<Type> newInputs;
  for (auto arg : block->getArguments())
    newInputs.push_back(arg.getType());
  funcOp.setType(FunctionType::get(ctx, newInputs,
                                   funcOp.getFunctionType().getResults()));
  return success();
}

void LoopScheduleToFSMPass::runOnOperation() {
  auto moduleOp = getOperation();

  SmallVector<loopschedule::LoopScheduleFuncSequentialOp> seqFuncs;
  SmallVector<loopschedule::LoopScheduleFuncPipelineOp> pipeFuncs;
  moduleOp.walk(
      [&](loopschedule::LoopScheduleFuncSequentialOp f) { seqFuncs.push_back(f); });
  moduleOp.walk(
      [&](loopschedule::LoopScheduleFuncPipelineOp f) { pipeFuncs.push_back(f); });

  for (auto funcOp : seqFuncs)
    hoistReturnedAllocsToArgs(funcOp);
  for (auto funcOp : pipeFuncs)
    hoistReturnedAllocsToArgs(funcOp);

  if (!disableFlattenMemrefs) {
    for (auto funcOp : seqFuncs) {
      if (failed(flattenMultiDimMemrefs(funcOp))) {
        signalPassFailure();
        return;
      }
    }
    for (auto funcOp : pipeFuncs) {
      if (failed(flattenMultiDimMemrefs(funcOp))) {
        signalPassFailure();
        return;
      }
    }
  }

  for (auto funcOp : seqFuncs) {
    if (failed(lowerFunction(funcOp))) {
      signalPassFailure();
      return;
    }
  }
  for (auto funcOp : pipeFuncs) {
    if (failed(lowerFunction(funcOp))) {
      signalPassFailure();
      return;
    }
  }
}

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
circt::createLoopScheduleToFSMPass() {
  return std::make_unique<LoopScheduleToFSMPass>();
}

std::unique_ptr<OperationPass<ModuleOp>>
circt::createLoopScheduleToFSMPass(
    const circt::LoopScheduleToFSMOptions &options) {
  return std::make_unique<LoopScheduleToFSMPass>(options);
}

void circt::registerLoopScheduleToFSM() {
  // Defined out-of-line to keep the registration in a single TU; the
  // generated GEN_PASS_REGISTRATION_LOOPSCHEDULETOFSM inline function
  // collides with `circt::registerCIRCTConversionPasses()` if exposed
  // from the public header.
  ::mlir::registerPass(
      []() -> std::unique_ptr<::mlir::Pass> {
        return circt::createLoopScheduleToFSMPass();
      });
}

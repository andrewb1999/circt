//===- LoopScheduleOps.td - LoopSchedule Op Definitions ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// LoopSchedule Ops are defined in tablegen.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCIT_LOOP_SCHEDULE_OPS_TD
#define CIRCIT_LOOP_SCHEDULE_OPS_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "circt/Dialect/LoopSchedule/LoopSchedule.td"
include "circt/Dialect/LoopSchedule/LoopScheduleInterfaces.td"
include "circt/Dialect/LoopSchedule/LoopScheduleLoweringInterfaces.td"

class LoopScheduleOp<string mnemonic, list<Trait> traits = []> :
  Op<LoopSchedule_Dialect, mnemonic, traits>;

def LoopSchedulePipelineOp : LoopScheduleOp<"pipeline", [LoopOpInterface]> {
  let summary = "LoopSchedule dialect pipeline-loop.";
  let description = [{
    The `loopschedule.pipeline` operation represents a statically scheduled
    pipeline stucture that executes while a condition is true. For more details,
    see: https://llvm.discourse.group/t/rfc-representing-pipelined-loops/4171.

    A pipeline captures the result of scheduling, and is not generally safe to
    transform, besides lowering to hardware dialects. For more discussion about
    relaxing this, see: https://github.com/llvm/circt/issues/2204.

    This is the top-level operation representing a high-level pipeline. It is
    not isolated from above, but could be if this is helpful. A pipeline
    contains a single `stages` region.

    The pipeline may accept an optional `inits`, similar to the SCF dialect,
    for representing loop-carried values like induction variables or reductions.
    When the pipeline starts execution, the registers indicated as `inits`
    by `loopschedule.terminator` should be initialized to the initial
    values specified in the `inits` section here. The `inits` relate to
    the initiation interval of the loop. The maximum distance in stages between
    where an `init` is used and where that `init` is registered must be
    less than the loop's initiation interval. For example, with II=1, each
    `init` must be used and registered in the same stage.

    The pipeline initiates new iterations while the condition operand of
    `loopschedule.terminator` is `true : i1`.

    The condition must be DECIDED within the first initiation interval: a
    new iteration is launched every II cycles from cycle 0, and the
    condition is the launch decision. A condition scheduled at cycle 0
    gates its own iteration's entry, so nothing speculative ever runs. A
    condition scheduled at cycle c, 0 < c <= II, resolves in the same cycle
    the next launch happens; the lowering gates that launch on it
    combinationally, so exactly one iteration — the "ghost" launched past
    the loop's first decided-false — is ever in flight speculatively, and
    the lowering squashes its observable effects with a per-stage kill
    chain carrying each in-flight iteration's own condition. That squash is
    only sufficient when every observable effect is scheduled at or after
    the condition's cycle, when the loop's results are unused (the ghost
    updates carried values before its condition resolves), and when no
    body access has dynamic latency (a speculative bus request cannot be
    abandoned). Beyond c = II a second speculative iteration would launch
    whose condition is computed from ghost-corrupted iter_args, so it
    cannot be trusted to squash anything.

    The verifier checks that the condition is ready by cycle II; the rest
    is not a structural property, so it is checked by the pass that solves
    the schedule (SCFToLoopSchedule), which is the only place the start
    times exist.

    The verifiers of a pipeline, a frame and a pipelined function also
    check the schedule against its ops' latencies (a memory access's port
    latency, an operator's from the function's `oplib.library`; an
    `arith.bitcast` takes its operand's): every op's operands ready by the
    cycle its phase issues in, an iter-arg's update visible by the next
    iteration's read of it, at most one op per operator instance
    (`loopschedule.binding`) in a cycle, or in a slot (offset modulo II) of
    a pipeline, and no more static accesses to a port there than its limit.

    The single-block `stages` region wraps `loopschedule.pipeline.stage`
    operations. It has a `loopschedule.terminator` terminator, which can
    both return results from the pipeline and register `inits`. Stages may
    access SSA values dominating the pipeline, as well as `inits`, which are
    block arguments.

    The optional `latency` attribute records the schedule's total iteration
    latency: the cycle (relative to an iteration's start) by which every op
    in the iteration has COMMITTED — including result-less effects like a
    static-port store, whose write lands `store latency` cycles after its
    issue stage. Lowerings must keep the pipeline's `done` deasserted until
    the last iteration has run `latency` cycles; they must not assume the
    stage list spans that long (tail stages carrying no live values may be
    absent or removed). When `latency` is absent, the stage count is the
    only depth information available.
  }];

  let arguments = (ins
    I64Attr:$II,
    OptionalAttr<I64Attr>:$tripCount,
    OptionalAttr<I64Attr>:$latency,
    Variadic<AnyType>:$inits
  );

  let results = (outs
    Variadic<AnyType>:$results
  );

  let regions = (region
    SizedRegion<1>:$stages
  );

  let hasCustomAssemblyFormat = 1;

  let hasVerifier = 1;

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "mlir::TypeRange":$resultTypes, "mlir::IntegerAttr":$II,
                   "std::optional<IntegerAttr>": $tripCount,
                   "mlir::ValueRange":$inits)>
  ];

  let extraClassDeclaration = [{
    Block &getStagesBlock() { return getStages().front(); }

    Block::BlockArgListType getBodyArgs() {
      return getStagesBlock().getArguments();
    }
    Block *getBodyBlock() {
      return &getStagesBlock();
    }
    Value getConditionValue();
    std::optional<uint64_t> getBound() {
      return getTripCount();
    }
    bool isPipelined() {
      return true;
    }

    bool canStall();
  }];
}

def LoopScheduleSequentialOp : LoopScheduleOp<"sequential", [LoopOpInterface]> {
  let summary = "LoopSchedule dialect sequential while-loop.";
  let description = [{
    The `loopschedule.sequential` operation represents a statically scheduled
    sequential loop that executes while a condition is true.

    A sequential loop captures the result of scheduling, and is not generally 
    safe to transform, besides lowering to hardware dialects. For more 
    discussion about relaxing this, see:
    https://github.com/llvm/circt/issues/2204.

    This is the top-level operation representing a sequential loop. It is
    not isolated from above, but could be if this is helpful. A sequential
    loop contains a single `schedule` region.

    The sequential loop may accept an optional `inits`, similar to the SCF
    dialect, for representing loop-carried values like induction variables or
    reductions. When the sequential loop starts execution, the registers
    indicated as `inits` by `loopschedule.terminator` should be initialized
    to the initial values specified in the `inits` section here.

    The loop initiates new iterations while the condition operand of
    `loopschedule.terminator` is `true : i1`. Unlike a pipeline, a sequential
    loop does NOT require the condition to come from the first phase: its FSM
    evaluates it in a decision state entered after the whole body has run (and
    before the first iteration), so any phase may produce it.

    The single-block `schedule` region wraps `loopschedule.step`
    operations. It has a `loopschedule.terminator` terminator, which can
    both return results from the loop and register `inits`. Steps may
    access SSA values dominating the loop, as well as `inits`, which are
    block arguments.

    In contrast to the `loopschedule.pipeline` op, sequential loops guarantee
    that only one iteration is in-flight at a time. `loopschedule.sequential`
    ops are also allowed to nest other sequential or pipeline loops within
    to represent nested loops.
  }];

  let arguments = (ins
    OptionalAttr<I64Attr>:$tripCount,
    Variadic<AnyType>:$inits
  );

  let results = (outs
    Variadic<AnyType>:$results
  );

  let regions = (region
    SizedRegion<1>:$schedule
  );

  let hasCustomAssemblyFormat = 1;

  let hasVerifier = 1;
  let hasCanonicalizer = 1;

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "mlir::TypeRange":$resultTypes,
                   "std::optional<IntegerAttr>": $tripCount,
                   "mlir::ValueRange":$inits)>
  ];

  let extraClassDeclaration = [{
    Block &getScheduleBlock() { return getSchedule().front(); }
    Block::BlockArgListType getBodyArgs() {
      return getScheduleBlock().getArguments();
    }
    Block *getBodyBlock() {
      return &getScheduleBlock();
    }
    Value getConditionValue();
    std::optional<uint64_t> getBound() {
      return getTripCount();
    }
    bool isPipelined() {
      return false;
    }
    bool canStall();
  }];
}

def LoopScheduleParOp : LoopScheduleOp<"par",
    [SingleBlockImplicitTerminator<"LoopScheduleYieldOp">, NoRegionArguments,
     RecursiveMemoryEffects]> {
  let summary = "Fork-join band of order-free parallel lanes";
  let description = [{
    `loopschedule.par` holds N sibling child ops (typically `affine.for`
    lane loops produced by cyclic-splitting a loop marked
    `loopschedule.parallel = N`) with fork-join semantics:

      - Children may execute concurrently or interleaved in ANY order; the
        op completes when all children complete. Sequential execution of
        the children, in any order, is a legal refinement — which is what
        makes the "leave it split" lowering trivially correct.
      - Races between children are permitted and resolve
        NONDETERMINISTICALLY (matching arbitrated hardware); they are not
        undefined behavior. Transforms may commit to any single
        interleaving but must not assume race-freedom.
      - Children communicate only through memory. Cross-child SSA use is
        verifier-rejected; the one exception is the terminator: each
        yielded value must be a result of a distinct direct child
        (lane-to-JOIN dataflow, e.g. per-lane reduction accumulators whose
        combine is emitted after the op).

    The op carries the parallelism license granted by the user's directive
    so that the mechanism-selection lowering (fuse to one lock-step loop
    when every lane port is statically served; inline as sequential
    siblings otherwise) is a structural rewrite requiring no dependence
    re-analysis.
  }];

  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{ attr-dict-with-keyword $body (`:` type($results)^)? }];

  let extraClassDeclaration = [{
    mlir::Block &getBodyBlock() { return getBody().front(); }
  }];

  let hasVerifier = 1;
}

def LoopScheduleOutlineOp : LoopScheduleOp<"outline",
    [SingleBlockImplicitTerminator<"LoopScheduleYieldOp">, NoRegionArguments,
     RecursiveMemoryEffects]> {
  let summary = "Request a module/FSM boundary around a scheduled region";
  let description = [{
    `loopschedule.outline` marks a single-entry/single-exit run of scheduled
    contents — a whole `loopschedule.sequential` nest, a group of steps, or
    any mix — for OUTLINED lowering: the FSM lowering emits the region's
    control as its own `fsm.machine` inside its own `hw.module`, instanced
    from the enclosing machine, instead of inlining its states into the
    function's one machine (the default).

    The boundary's hardware contract is that NO combinational path crosses
    it in either direction: the child's `done` is exported through a
    register (costing one cycle per invocation), and `start` is
    register-sourced on the parent side (a Moore state decode plus the
    registered issue-arm). An outline boundary therefore never extends a
    cross-machine decode cascade.

    Capture is IMPLICIT — the region reads enclosing values directly, like
    every non-function region op in this dialect; the lowering computes the
    module ports at emission. Only values defined inside and used outside
    must be yielded, becoming the op's results.

    The op is a lowering-structure marker, not a scheduling construct: it
    must not change the schedule, and a pass may ERASE it (splicing the
    region's contents in place and forwarding the yielded values) without
    touching the schedule underneath — see `inlineIntoParent`. It is
    deliberately NOT canonicalized away: boundary placement is policy.
  }];

  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{ attr-dict-with-keyword $body (`:` type($results)^)? }];

  let extraClassDeclaration = [{
    mlir::Block &getBodyBlock() { return getBody().front(); }
    /// Erase the boundary marker: splice the region's contents in place of
    /// the op, replace each result with the corresponding yielded value and
    /// erase the op (and its terminator). The schedule underneath is
    /// untouched.
    void inlineIntoParent();
  }];

  let hasVerifier = 1;
}

def LoopScheduleTerminatorOp : LoopScheduleOp<"terminator",
    [ParentOneOf<["LoopSchedulePipelineOp", "LoopScheduleSequentialOp"]>, Terminator, AttrSizedOperandSegments]> {
  let summary = "LoopSchedule dialect terminator.";
  let description = [{
    The `loopschedule.terminator` operation represents the terminator of
    a `loopschedule.pipeline` or `loopschedule.sequential` op.

    The `condition` operand is an `i1` value that controls whether the loop
    initiates a new iteration. It must be produced by a phase
    (`loopschedule.pipeline.stage` or `loopschedule.step`) of the body; for
    a pipeline, the schedule must decide it within the first initiation
    interval (see `loopschedule.pipeline`'s late-condition contract —
    enforced by SCFToLoopSchedule, where the start times exist).

    The `results` section accepts a variadic list of values which become the
    loop's return values. These must be results of a phase, and their types
    must match the loop's return types. The results need not be defined in
    the final phase, and it is up to lowering passes to preserve these values
    until the final phase is complete.

    The optional `await` section accepts a variadic list of
    `!loopschedule.handle` values. Before the terminator fires its transition,
    every listed handle must have completed. This is a shorthand for an
    iteration-boundary barrier on launched children whose completion value is
    not otherwise consumed in the body.
  }];

  let arguments = (ins
    I1:$condition,
    Variadic<AnyType>:$results,
    Variadic<HandleType>:$await
  );

  let assemblyFormat = [{
    `condition` `(` $condition `)` `,`
    (`await` `(` $await^ `)` `,`)?
    `results` `(` $results `)`
    (`:` type($results)^)? attr-dict
  }];

  let hasVerifier = 1;
}

def LoopScheduleLoadOp : LoopScheduleOp<"load",
     [TypesMatchWith<"result type matches element type of 'memref'",
                     "memref", "result",
                     "::llvm::cast<MemRefType>($_self).getElementType()">,
      DeclareOpInterfaceMethods<HWLoadLoweringInterface,
          ["getMemoryValue", "getAddrWidths", "getReadLatency",
           "requiresReadEnable"]>
      ]> {
  let summary = "load operation";
  let description = [{
  }];

  let arguments = (ins Arg<AnyMemRef, "the reference to load from",
                           [MemRead]>:$memref,
                       Variadic<AnyTypeOf<[AnyInteger, Index]>>:$indices,
                       DefaultValuedOptionalAttr<BoolAttr, "false">:$nontemporal);
  let results = (outs AnyType:$result);

  let extraClassDeclaration = [{
    Value getMemRef() { return getOperand(0); }
    void setMemRef(Value value) { setOperand(0, value); }
    MemRefType getMemRefType() {
      return ::llvm::cast<MemRefType>(getMemRef().getType());
    }
  }];

  /* let hasFolder = 1; */
  let hasVerifier = 1;

  let assemblyFormat = "$memref `[` $indices `:` type($indices) `]` attr-dict `:` type($memref)";
}

def LoopScheduleStoreOp : LoopScheduleOp<"store",
     [TypesMatchWith<"type of 'value' matches element type of 'memref'",
                     "memref", "value",
                     "::llvm::cast<MemRefType>($_self).getElementType()">,
      DeclareOpInterfaceMethods<HWStoreLoweringInterface,
          ["getMemoryValue", "getValueToStore", "getAddrWidths",
           "getWriteLatency"]>
      ]> {
  let summary = "store operation";
  let description = [{
  }];

  let arguments = (ins AnyType:$value,
                       Arg<AnyMemRef, "the reference to store to",
                           [MemWrite]>:$memref,
                       Variadic<AnyTypeOf<[AnyInteger, Index]>>:$indices,
                       DefaultValuedOptionalAttr<BoolAttr, "false">:$nontemporal);

  let builders = [
    OpBuilder<(ins "Value":$valueToStore, "Value":$memref), [{
      $_state.addOperands(valueToStore);
      $_state.addOperands(memref);
    }]>];

  let extraClassDeclaration = [{
      Value getMemRef() { return getOperand(1); }
      void setMemRef(Value value) { setOperand(1, value); }
      MemRefType getMemRefType() {
        return ::llvm::cast<MemRefType>(getMemRef().getType());
      }
  }];

  /* let hasFolder = 1; */
  let hasVerifier = 1;

  let assemblyFormat = [{
    $value `,` $memref `[` $indices `:` type($indices) `]` attr-dict `:` type($memref)
  }];
}

def LoopScheduleDependenciesOp : LoopScheduleOp<"dependencies",
     [NoRegionArguments, SingleBlock, NoTerminator, SymbolName,
      SymbolVisibility, Symbol]> {
  let summary = "Memory Dependencies operation";
  let description = [{
  }];

  let arguments = (ins SymbolNameAttr:$sym_name,
                       OptionalAttr<StrAttr>:$sym_visibility);
  let assemblyFormat = "$sym_name $body attr-dict";
  let regions = (region SizedRegion<1>:$body);

  let extraClassDeclaration = [{
    // OpAsmOpInterface
    /* static ::llvm::StringRef getDefaultDialect() { return "loopschedule"; } */

    // SymbolOpInterface
    static bool isOptionalSymbol() { return false; }

    // Convenience
    ::mlir::Block *getBodyBlock() {
      return &getBody().getBlocks().front();
    }
  }];

  let skipDefaultBuilders = true;
  let builders = [
    OpBuilder<(ins "mlir::StringAttr":$sym_name), [{
      ::mlir::Region* region = $_state.addRegion();
      region->push_back(new ::mlir::Block());
      $_state.getOrAddProperties<Properties>().sym_name = sym_name;
    }]>
  ];
  /* let hasVerifier = 1; */
}

def LoopScheduleDependsOnOp : LoopScheduleOp<"depends_on",
    [
    HasParent<"LoopScheduleDependenciesOp">,
    NoTerminator
    ]> {
  let summary = "Defines the accesses that an op depends on";
  let description = [{
  }];

  let arguments = (ins StrAttr:$accessName);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$accessName $body attr-dict";

  let extraClassDeclaration = [{
    // Convenience
    ::mlir::Block *getBodyBlock() {
      return &getBody().getBlocks().front();
    }
  }];
  let skipDefaultBuilders = true;
  let builders = [
    OpBuilder<(ins "mlir::StringAttr":$accessName), [{
      ::mlir::Region* region = $_state.addRegion();
      region->push_back(new ::mlir::Block());
      $_state.getOrAddProperties<Properties>().accessName = accessName;
    }]>
  ];
  /* let hasVerifier = 1; */
}

def LoopScheduleAccessOp : LoopScheduleOp<"access",
    [
      HasParent<"LoopScheduleDependsOnOp">
    ]> {
  let summary = "Defines an access that another op depends on";
  let description = [{
    A dependence of the enclosing `depends_on`'s access on this one. Without
    `dist`, the two run in the same iteration of every loop around both and
    this one comes first. With `dist<d>`, the dependence is carried by the
    innermost loop around both, at least `d` iterations apart: the only kind
    a pipeline over that loop has to schedule.

    `outer<L, [d_1, ..., d_m]>` marks a dependence carried by an outer loop
    instead: the loop at depth L (1 = outermost; every loop around it
    counts, affine or not), at least
    `dist` iterations apart there, and at least `d_i` iterations apart (a
    lower bound, possibly negative) in each of the m loops below it around
    both accesses at the time the table was built. The scheduler ignores
    these, since an inner loop finishes before the outer one moves on.
    SCFWhileLoopFlattening, which merges such loops into one pipeline, turns
    them into distances in the merged loop's iterations.
  }];

  let arguments = (ins StrAttr:$accessName,
                       OptionalAttr<ConfinedAttr<I64Attr, [IntMinValue<1>]>>:$dist,
                       OptionalAttr<ConfinedAttr<I64Attr, [IntMinValue<1>]>>:$outerDepth,
                       OptionalAttr<DenseI64ArrayAttr>:$innerDist);
  let hasCustomAssemblyFormat = 1;
}

def LoopScheduleYieldOp : LoopScheduleOp<"yield", [Pure, ReturnLike, Terminator,
    ParentOneOf<["LoopScheduleIfOp", "LoopScheduleFrameOp",
                 "LoopScheduleAtOp", "LoopScheduleLaunchOp",
                 "LoopScheduleParOp", "LoopScheduleOutlineOp"]>]> {
  let summary = "Terminator yielding values to the enclosing region-bearing op";
  let description = [{
    Shared terminator op. Used as the terminator of:
      - `loopschedule.if`'s body region (yields the op's results),
      - `loopschedule.frame`'s await region (yields values that feed the
        body region's entry-block args),
      - `loopschedule.frame`'s body region (yields the frame op's results),
      - `loopschedule.at`'s body region (yields the at op's results),
      - `loopschedule.launch`'s body region (yields child loop results,
        though the launch op's only surface result is a handle),
      - `loopschedule.par`'s body region (yields each lane's result to the
        join; every operand must come from a distinct direct child),
      - `loopschedule.outline`'s body region (yields the values defined
        inside the boundary that are used outside it).

    The verifier dispatches on the parent op + enclosing region to enforce
    the right type-matching rule.
  }];

  let arguments = (ins Variadic<AnyType>:$results);
  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>];

  let assemblyFormat =
      [{  attr-dict ($results^ `:` type($results))? }];

  let hasVerifier = 1;
}

def LoopScheduleIfOp : LoopScheduleOp<"if",
       [SingleBlockImplicitTerminator<"LoopScheduleYieldOp">,
        NoRegionArguments]> {
  let summary = "Conditional if operator";

  let arguments = (ins
    I1:$cond
  );

  let results = (outs
    Variadic<AnyType>:$output
  );

  let regions = (region
    SizedRegion<1>:$body
  );
  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "TypeRange":$resultTypes, "Value":$cond)>
  ];

  let hasCustomAssemblyFormat = 1;
}

def LoopScheduleBufferOp : LoopScheduleOp<"buffer", [Pure, SameOperandsAndResultType]> {
  let summary = "Explicitly ensures the schedule delays a value by 1 clock cycle";

  let arguments = (ins AnyType:$input);
  let results = (outs AnyType:$output);

  let assemblyFormat =
      [{  $input attr-dict `:` type($output) }];
}

def LoopScheduleFMaddOp : LoopScheduleOp<"fmadd", [
    Pure, AllTypesMatch<["a", "b", "addend", "result"]>]> {
  let summary = "Floating-point multiply-add, unfused";
  let description = [{
    `a * b + addend`, unfused: the product is rounded, then the sum, exactly
    as an `arith.mulf` followed by an `arith.addf`. It is one operator
    where the target has one for the pair (Versal's DSPFP32, its multiplier
    feeding its adder: Vitis HLS's `fmadd`), which saves the product's
    register and a DSP.

    ```mlir
    %r = loopschedule.fmadd %a, %b, %c : f32
    ```
  }];

  let arguments = (ins AnyFloat:$a, AnyFloat:$b, AnyFloat:$addend);
  let results = (outs AnyFloat:$result);
  let assemblyFormat = [{
    $a `,` $b `,` $addend attr-dict `:` type($result)
  }];
}

// The running value of a `loopschedule.fmacc`, held in its operator.
def AccumulatorState : Resource<"::circt::loopschedule::AccumulatorResource">;

def LoopScheduleFMaccOp : LoopScheduleOp<"fmacc", [
    MemoryEffects<[MemRead<AccumulatorState>, MemWrite<AccumulatorState>]>,
    AllTypesMatch<["a", "b", "result"]>]> {
  let summary = "Floating-point multiply-accumulate across executions";
  let description = [{
    Sums products across its executions. Each execution returns
    `acc + a * b`, unfused (the product is rounded, then the sum, as an
    `arith.mulf` followed by an `arith.addf`), where `acc` is the op's
    result from its previous execution, or +0 for its first execution and
    for one following an execution with `last` set.

    ```mlir
    %s = loopschedule.fmacc %a, %b, %last : f32
    ```

    Each execution is a beat of the operator, which holds the running value
    (Versal's DSPFP32 multiply-accumulator: Vitis HLS's `fmacc`), so a loop
    that accumulates this way carries no register and no recurrence for it.
    The operator learns the cycles its op issues on a `valid` port (the
    hw_match role of that name).

    The running value is state, read and written by every execution: the
    op is never speculated, duplicated, merged, moved across another, or
    given an operator another op also uses.
  }];

  let arguments = (ins AnyFloat:$a, AnyFloat:$b, I1:$last);
  let results = (outs AnyFloat:$result);
  let assemblyFormat = [{
    $a `,` $b `,` $last attr-dict `:` type($result)
  }];
}

//===----------------------------------------------------------------------===//
// Frames + handles (new sequential-loop surface).
//
// See `LOOPSCHEDULE_FRAMES_HANDLES.md` in the amc-dialect repo root for the
// full design. This slice adds the ops/type so they round-trip; no emitter
// or consumer uses them yet.
//===----------------------------------------------------------------------===//

def LoopScheduleFrameOp : LoopScheduleOp<"frame",
    [PhaseOpInterface,
     SingleBlockImplicitTerminator<"LoopScheduleYieldOp">]> {
  let summary = "Statically-timed window inside a sequential loop.";
  let description = [{
    A `loopschedule.frame` op bounds a statically-timed region of work within
    a sequential loop body. It has two regions:

      - **await region** (first, always present, may be empty-bodied):
        contains `loopschedule.await` ops that block the frame's start until
        their handle operands complete. Terminated by `loopschedule.yield`
        whose operands become the body region's entry-block args.
      - **body region** (second, after the `do` keyword): statically timed.
        Contains `loopschedule.at` and `loopschedule.launch` ops. The body's
        latency is the max of (offset + op latency) across its children, and
        is compile-time known. Terminated by `loopschedule.yield` whose
        operands become the frame op's SSA results.

    The assembly syntax mirrors `scf.while`:

        %a, %b = loopschedule.frame -> (i32, i32) {
          // await region
          loopschedule.yield
        } do {
        ^body:
          // body region (statically timed)
          loopschedule.yield %x, %y : i32, i32
        }
  }];

  let results = (outs Variadic<AnyType>:$results);

  let regions = (region
    SizedRegion<1>:$awaitRegion,
    SizedRegion<1>:$bodyRegion
  );

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasCanonicalizer = 1;

  let extraClassDeclaration = [{
    Block &getAwaitBlock() { return getAwaitRegion().front(); }
    Block &getBodyBlock() { return getBodyRegion().front(); }
    LoopScheduleYieldOp getAwaitYield();
    LoopScheduleYieldOp getBodyYield();

    std::string getRegisterNamePrefix() { return "frame"; }
    bool isStatic() { return true; }
    std::optional<uint64_t> getStartTime() { return std::nullopt; }
  }];
}

def LoopScheduleAtOp : LoopScheduleOp<"at",
    [ParentOneOf<["LoopScheduleFrameOp", "LoopSchedulePipelineOp",
                  "LoopScheduleFuncPipelineOp"]>,
     PhaseOpInterface,
     SingleBlockImplicitTerminator<"LoopScheduleYieldOp">,
     NoRegionArguments]> {
  let summary = "Offset wrapper for a phase of work in a frame or pipeline.";
  let description = [{
    Marks that the ops in its single-block body execute `offset` cycles
    after the enclosing parent's start. Values yielded by the region's
    terminator become the `at` op's results, visible to later phases.

    `loopschedule.at` may appear:
      - inside a `loopschedule.frame`'s body region (statically-timed work
        within a sequential loop), or
      - directly inside a `loopschedule.pipeline`'s stages region (a
        pipeline phase, where `offset` is the absolute cycle within the
        pipeline body).
  }];

  let arguments = (ins I64Attr:$offset);
  let results = (outs Variadic<AnyType>:$results);

  let regions = (region SizedRegion<1>:$body);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "mlir::TypeRange":$resultTypes, "mlir::IntegerAttr":$offset)>
  ];

  let extraClassDeclaration = [{
    Block &getBodyBlock() { return getBody().front(); }
    LoopScheduleYieldOp getYieldOp();

    // PhaseOpInterface
    bool isStatic() { return true; }
    std::optional<uint64_t> getStartTime() { return getOffset(); }
    std::string getRegisterNamePrefix();
    unsigned getStageNumber();
  }];
}

def LoopScheduleLaunchOp : LoopScheduleOp<"launch",
    [HasParent<"LoopScheduleAtOp">,
     SingleBlockImplicitTerminator<"LoopScheduleYieldOp">,
     NoRegionArguments]> {
  let summary = "Issue a variable-latency op or child loop.";
  let description = [{
    Fires when the enclosing `loopschedule.at` is entered (at the at's
    offset relative to the surrounding frame or pipeline). Returns
    immediately with a `!loopschedule.handle` SSA value representing
    completion; a later frame's `loopschedule.await`, or — for in-pipeline
    dynamic-latency ops — a later-stage `loopschedule.expect`, picks up
    that handle to block until the launched work is done.

    Two forms of launch body:
      - Frame-level: the body contains exactly one child loop op
        (`loopschedule.sequential` or `loopschedule.pipeline`), plus a
        terminating `loopschedule.yield` forwarding the child's values.
        The handle is consumed by `loopschedule.await` in a later frame.
      - Pipeline-level: the body contains a dynamic-latency op (e.g. an
        `amc.load` on a dynamic port), plus a terminating
        `loopschedule.yield` forwarding that op's results. The handle is
        consumed by `loopschedule.expect` in a later `loopschedule.at`
        stage of the same pipeline — the stage scheduled exactly
        `latency(op)` cycles after the launch's at-stage.

    `loopschedule.launch` may appear only inside a `loopschedule.at` body.
    Multiple launches may share an `at`; they all start at the at's offset.

    A pipeline-level launch may carry a PREDICATE (`loopschedule.launch if
    %p`): the op is issued only on the iterations where `%p` holds (a load
    under an `if`), and its `loopschedule.expect` carries the same
    condition, delayed to the expect's stage, so the pipeline waits for,
    and consumes, a response only where a request went out.
  }];

  let arguments = (ins Optional<I1>:$predicate);
  let results = (outs HandleType:$handle);

  let regions = (region SizedRegion<1>:$body);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "Type":$handle, CArg<"Value", "{}">:$predicate)>
  ];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    Block &getBodyBlock() { return getBody().front(); }
    LoopScheduleYieldOp getYieldOp();
  }];
}

def LoopScheduleExpectOp : LoopScheduleOp<"expect",
    [HasParent<"LoopScheduleAtOp">]> {
  let summary = "Consume a pipeline-scoped launch handle at the cycle its "
                "result is expected to be ready.";
  let description = [{
    Marks the cycle (the enclosing `loopschedule.at`'s offset) at which the
    pipeline expects the handle's underlying dynamic-latency op to have
    completed. The op takes a `!loopschedule.handle` produced by a
    `loopschedule.launch` in an earlier stage of the *same* pipeline, and
    yields SSA values matching the launch's body-level
    `loopschedule.yield` types.

    Consumers in the expect's stage use the expect's results directly;
    later stages pick them up through the pipeline's normal stage-register
    chain. Downstream FSM lowering uses the expect's stage and handle to
    gate pipeline stage-enables on the launch's completion signal — if the
    signal is not asserted by the expect's cycle, the whole pipeline
    stalls until it is.

    The expect's stage must sit exactly `latency(op)` cycles after the
    launch's stage, where `latency(op)` is the nominal latency the
    scheduler assigned to the wrapped op. (Enforced structurally by the
    scheduler; not checked here.)

    The expect of a predicated launch carries its predicate (`if %p`), the
    launch's condition as it reaches the expect's stage: on an iteration
    where it is false no request was issued, so the expect neither waits
    nor consumes, and its results are undefined.
  }];

  let arguments = (ins HandleType:$handle, Optional<I1>:$predicate);
  let results = (outs Variadic<AnyType>:$results);

  let builders = [
    OpBuilder<(ins "TypeRange":$results, "Value":$handle), [{
      build($_builder, $_state, results, handle, Value());
    }]>
  ];

  let assemblyFormat = [{
    $handle (`if` $predicate^)? attr-dict (`:` type($results)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// The `loopschedule.launch` that produced the consumed handle, or
    /// null if the handle is not produced by a launch in the same
    /// pipeline.
    LoopScheduleLaunchOp getLaunchOp();
  }];
}

def LoopScheduleAwaitOp : LoopScheduleOp<"await",
    [HasParent<"LoopScheduleFrameOp">]> {
  let summary = "Barrier on one or more child-completion handles.";
  let description = [{
    Consumes one or more `!loopschedule.handle` operands and (optionally)
    forwards values produced by the launched children. The enclosing frame's
    await region as a whole is a barrier: the frame body does not start
    until every await in the region has completed.

    `from` says which of the children's results, all of them counted in order,
    each of the values is. Without it they are the last ones.

    `loopschedule.await` may appear only inside a frame's await region
    (the first region of a `loopschedule.frame`). The verifier enforces this.
  }];

  let arguments = (ins Variadic<HandleType>:$handles,
                       OptionalAttr<DenseI64ArrayAttr>:$from);
  let results = (outs Variadic<AnyType>:$results);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def LoopScheduleIterArgUpdateOp : LoopScheduleOp<"iter_arg_update",
    [HasParent<"LoopScheduleAtOp">,
     TypesMatchWith<"iter-arg type matches new-value type",
                    "value", "iterArg",
                    "$_self">]> {
  let summary = "Phi-style update of a sequential loop iter-arg.";
  let description = [{
    Writes `value` into the iter-arg `iterArg` at the offset of the enclosing
    `loopschedule.at` region. In the final shape, `iterArg` is expected to be
    an iter-arg block argument of the surrounding `loopschedule.sequential`
    op, and this update must appear in the final frame's body (at most once
    per iter-arg per iteration). This slice only enforces the immediate
    parent-is-an-`at` constraint; tighter checks come with the emitter.
  }];

  let arguments = (ins AnyType:$iterArg, AnyType:$value);

  let assemblyFormat = [{
    $iterArg `=` $value attr-dict `:` type($value)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Func-level container ops
//
// `loopschedule.func_sequential` and `loopschedule.func_pipeline` replace
// `func.func` as the top-level container after SCFToLoopSchedule. Each
// holds a single body region whose contents are constrained to be a valid
// schedule (allocations + init ops first, then frames or pipeline stages,
// then a `loopschedule.return`).
//
// Both ops carry FunctionOpInterface so external passes that walk function-
// like ops (symbol resolution, call resolution, walk-the-module utilities)
// continue to work. They are SymbolOp + Callable so `func.call @foo` can
// still target them.
//===----------------------------------------------------------------------===//

class LoopScheduleFuncOpBase<string mnemonic, list<Trait> traits = []> :
    LoopScheduleOp<mnemonic, !listconcat(traits, [
      AutomaticAllocationScope,
      SymbolName,
      SymbolVisibility,
      FunctionOpInterface,
      IsolatedFromAbove,
      Symbol,
      CallableOpInterface,
      OpAsmOpInterface
    ])> {
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$function_type,
    // Block-level control protocol of the eventual hardware kernel:
    // "axil_handshake" (start/done via an s_axilite control slave) or "handshake"
    // (raw start/ready/done handshake, ap_ctrl_none). Absent means
    // unspecified, which downstream lowering treats like "handshake". Printed
    // as a dedicated `control = <kind>` clause rather than living in the
    // discardable attribute dictionary.
    OptionalAttr<StrAttr>:$control_interface,
    OptionalAttr<StrAttr>:$sym_visibility,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );

  let regions = (region AnyRegion:$body);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    //===------------------------------------------------------------------===//
    // FunctionOpInterface
    //===------------------------------------------------------------------===//

    ::llvm::ArrayRef<::mlir::Type> getArgumentTypes() {
      return getFunctionType().getInputs();
    }
    ::llvm::ArrayRef<::mlir::Type> getResultTypes() {
      return getFunctionType().getResults();
    }
    ::mlir::Region *getCallableRegion() {
      return isExternal() ? nullptr : &getBody();
    }

    //===------------------------------------------------------------------===//
    // CallableOpInterface
    //===------------------------------------------------------------------===//

    ::llvm::ArrayRef<::mlir::Type> getCallableResults() {
      return getFunctionType().getResults();
    }
    ::mlir::ArrayAttr getCallableArgAttrs() {
      return getArgAttrs().value_or(nullptr);
    }
    ::mlir::ArrayAttr getCallableResAttrs() {
      return getResAttrs().value_or(nullptr);
    }
  }];
}

def LoopScheduleFuncSequentialOp
    : LoopScheduleFuncOpBase<"func_sequential"> {
  let summary = "LoopSchedule sequential function-level container.";
  let description = [{
    A function whose body is a sequential schedule: allocations + init ops,
    followed by zero or more `loopschedule.frame` ops in monotonic phase
    order, terminated by `loopschedule.return`. Replaces `func.func` as the
    top-level container after SCFToLoopSchedule for the non-pipelined case.

    No iter-args, no II — execution semantics match the existing
    func-level lowering: frames execute in order and the function returns
    once the last frame completes.
  }];

  let builders = [
    OpBuilder<(ins
      "::mlir::StringRef":$name,
      "::mlir::FunctionType":$type,
      CArg<"::llvm::ArrayRef<::mlir::NamedAttribute>", "{}">:$attrs,
      CArg<"::llvm::ArrayRef<::mlir::DictionaryAttr>", "{}">:$argAttrs)>
  ];
}

def LoopScheduleFuncPipelineOp
    : LoopScheduleFuncOpBase<"func_pipeline"> {
  let summary = "LoopSchedule pipelined function-level container.";
  let description = [{
    A function whose body is a pipelined schedule: allocations + init ops,
    followed by `loopschedule.at` stages at increasing offsets, terminated
    by `loopschedule.return`. New invocations may be issued every `II`
    cycles. Replaces `func.func` as the top-level container after
    SCFToLoopSchedule for the pipelined case.

    No iter-args (function arguments are fresh per transaction). The
    scheduling problem is a `ChainingModuloProblem` so resource sharing
    across overlapping in-flight transactions is bounded by II, even when
    the dependence graph itself has no cyclic edges.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$function_type,
    I64Attr:$II,
    // See LoopScheduleFuncOpBase — same `control = <kind>` clause.
    OptionalAttr<StrAttr>:$control_interface,
    OptionalAttr<StrAttr>:$sym_visibility,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );

  let builders = [
    OpBuilder<(ins
      "::mlir::StringRef":$name,
      "::mlir::FunctionType":$type,
      "::mlir::IntegerAttr":$II,
      CArg<"::llvm::ArrayRef<::mlir::NamedAttribute>", "{}">:$attrs,
      CArg<"::llvm::ArrayRef<::mlir::DictionaryAttr>", "{}">:$argAttrs)>
  ];
}

def LoopScheduleCallOp : LoopScheduleOp<"call", [
    CallOpInterface,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>
  ]> {
  let summary = "Call a loopschedule func-level container.";
  let description = [{
    Invokes a `loopschedule.func_sequential` or `loopschedule.func_pipeline`
    by symbol. Semantics mirror `func.call`: operand types must match the
    callee's argument types and result types must match the callee's
    return types. The caller blocks on completion of the callee before
    its results become available.

    This op exists so that `func.call` targeting schedule-level callees
    can be rewritten into a form that downstream LoopSchedule-aware passes
    (and eventually the LoopScheduleToFSM lowering) can reason about.
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    Variadic<AnyType>:$operands,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );

  let results = (outs Variadic<AnyType>:$results);

  let assemblyFormat = [{
    $callee `(` $operands `)` attr-dict `:` functional-type($operands, $results)
  }];

  let builders = [
    OpBuilder<(ins "::mlir::SymbolRefAttr":$callee,
                   "::mlir::TypeRange":$results,
                   CArg<"::mlir::ValueRange", "{}">:$operands), [{
      $_state.addOperands(operands);
      $_state.addAttribute("callee", callee);
      $_state.addTypes(results);
    }]>,
    OpBuilder<(ins "::mlir::StringAttr":$callee,
                   "::mlir::TypeRange":$results,
                   CArg<"::mlir::ValueRange", "{}">:$operands), [{
      build($_builder, $_state,
            ::mlir::SymbolRefAttr::get(callee), results, operands);
    }]>,
    OpBuilder<(ins "::llvm::StringRef":$callee,
                   "::mlir::TypeRange":$results,
                   CArg<"::mlir::ValueRange", "{}">:$operands), [{
      build($_builder, $_state,
            ::mlir::StringAttr::get($_builder.getContext(), callee),
            results, operands);
    }]>
  ];

  let extraClassDeclaration = [{
    ::mlir::FunctionType getCalleeType();

    ::mlir::OperandRange getArgOperands() { return getOperands(); }
    ::mlir::MutableOperandRange getArgOperandsMutable() {
      return getOperandsMutable();
    }

    ::mlir::CallInterfaceCallable getCallableForCallee() {
      return (*this)->getAttrOfType<::mlir::SymbolRefAttr>("callee");
    }
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callee) {
      (*this)->setAttr("callee", ::llvm::cast<::mlir::SymbolRefAttr>(callee));
    }
  }];
}

def LoopScheduleReturnOp : LoopScheduleOp<"return",
    [Pure, ReturnLike, Terminator,
     ParentOneOf<["LoopScheduleFuncSequentialOp",
                  "LoopScheduleFuncPipelineOp"]>]> {
  let summary = "Return from a loopschedule func-level container.";
  let description = [{
    Terminator for `loopschedule.func_sequential` and
    `loopschedule.func_pipeline` bodies. Operand types must match the
    parent op's result types.
  }];

  let arguments = (ins Variadic<AnyType>:$operands);

  let assemblyFormat = [{
    attr-dict ($operands^ `:` type($operands))?
  }];

  let hasVerifier = 1;
}

#endif // CIRCIT_LOOP_SCHEDULE_OPS_TD

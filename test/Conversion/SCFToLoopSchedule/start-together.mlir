// RUN: circt-opt --pass-pipeline="builtin.module(convert-scf-to-loopschedule{cycle-time-ns=3.0})" %s | FileCheck %s --check-prefixes=CHECK,SIMPLEX
// RUN: %if or-tools %{ circt-opt --pass-pipeline="builtin.module(convert-scf-to-loopschedule-cpsat{cycle-time-ns=3.0 cpsat-workers=1 cpsat-cycle-slack=0})" %s | FileCheck %s %}

// Operations of one group (`loopschedule.together`) start in one cycle, with both
// schedulers: the first of two multiplies waits for the second, whose operand
// comes a cycle later.

oplib.library @lib {
  oplib.operator @add_comb latency<0>, incDelay<1.0>, outDelay<1.0> {
    oplib.target @arith_addi_i32(%a: i32, %b: i32) -> i32 {
      %0 = oplib.operation "arith.addi"(%a, %b : i32, i32) : i32
      oplib.output %0 : i32
    }
    oplib.hw_match(@arith_addi_i32 : (i32, i32) -> i32) produce (in %a : i32, in %b : i32) {
      %0 = oplib.hw_instance "add" @add_comb(lhs: %a : i32, rhs: %b : i32) -> (out: i32)
      oplib.hw_return %0 : i32
    }
  }
  oplib.operator @mul_l1 latency<1>, incDelay<2.0>, outDelay<0.5> attributes {amc.area_dsp = 1 : i64} {
    oplib.target @arith_muli_i32(%a: i32, %b: i32) -> i32 {
      %0 = oplib.operation "arith.muli"(%a, %b : i32, i32) : i32
      oplib.output %0 : i32
    }
    oplib.hw_match(@arith_muli_i32 : (i32, i32) -> i32) produce (clk %clk : i1, reset %rst : i1, ce %ce : i1, in %a : i32, in %b : i32) {
      %0 = oplib.hw_instance "mul" @mul_l1(clk: %clk : i1, reset: %rst : i1, ce: %ce : i1, lhs: %a : i32, rhs: %b : i32) -> (out: i32)
      oplib.hw_return %0 : i32
    }
  }
  oplib.operator @mul_shared latency<1>, incDelay<2.0>, outDelay<0.5>, limit<1> attributes {amc.area_dsp = 1 : i64} {
    oplib.target @arith_muli_i32(%a: i32, %b: i32) -> i32 {
      %0 = oplib.operation "arith.muli"(%a, %b : i32, i32) : i32
      oplib.output %0 : i32
    }
    oplib.hw_match(@arith_muli_i32 : (i32, i32) -> i32) produce (clk %clk : i1, reset %rst : i1, ce %ce : i1, in %a : i32, in %b : i32) {
      %0 = oplib.hw_instance "mul" @mul_l1(clk: %clk : i1, reset: %rst : i1, ce: %ce : i1, lhs: %a : i32, rhs: %b : i32) -> (out: i32)
      oplib.hw_return %0 : i32
    }
  }
}

hw.module.extern @add_comb(in %lhs : i32 {oplib.operand = 0 : i32}, in %rhs : i32 {oplib.operand = 1 : i32}, out out : i32 {oplib.result = 0 : i32})
hw.module.extern @mul_l1(in %clk : i1 {oplib.clock}, in %reset : i1 {oplib.reset}, in %ce : i1 {oplib.enable}, in %lhs : i32 {oplib.operand = 0 : i32}, in %rhs : i32 {oplib.operand = 1 : i32}, out out : i32 {oplib.result = 0 : i32})

// SIMPLEX-LABEL: loopschedule.func_sequential @alone
// SIMPLEX:         loopschedule.pipeline II = 1
// SIMPLEX:         loopschedule.at 0
// SIMPLEX:           arith.muli
// SIMPLEX:         loopschedule.at 1
// SIMPLEX:           arith.muli
func.func @alone(%x: i32, %y: i32) -> i32 attributes {oplib.library = @lib} {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c16 = arith.constant 16 : i32
  %r:2 = scf.while (%i = %c0, %last = %c0) : (i32, i32) -> (i32, i32) {
    %cond = arith.cmpi slt, %i, %c16 : i32
    scf.condition(%cond) %i, %last : i32, i32
  } do {
  ^bb0(%i: i32, %last: i32):
    %a = arith.addi %i, %x {loopschedule.operator = @add_comb} : i32
    %b = arith.addi %a, %y {loopschedule.operator = @add_comb} : i32
    %m = arith.muli %i, %y {loopschedule.operator = @mul_l1} : i32
    %n = arith.muli %b, %y {loopschedule.operator = @mul_l1} : i32
    %s = arith.addi %m, %n {loopschedule.operator = @add_comb} : i32
    %next = arith.addi %i, %c1 {loopschedule.operator = @add_comb} : i32
    scf.yield %next, %s : i32, i32
  } attributes {hls.pipeline, loopschedule.trip_count = 16 : i64}
  return %r#1 : i32
}

// CHECK-LABEL: loopschedule.func_sequential @together
// CHECK:         loopschedule.pipeline II = 1
// CHECK:         loopschedule.at 0
// CHECK-NOT:       arith.muli
// CHECK:         loopschedule.at 1
// CHECK-COUNT-2:   arith.muli
// CHECK:         loopschedule.at 2
func.func @together(%x: i32, %y: i32) -> i32 attributes {oplib.library = @lib} {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c16 = arith.constant 16 : i32
  %r:2 = scf.while (%i = %c0, %last = %c0) : (i32, i32) -> (i32, i32) {
    %cond = arith.cmpi slt, %i, %c16 : i32
    scf.condition(%cond) %i, %last : i32, i32
  } do {
  ^bb0(%i: i32, %last: i32):
    %a = arith.addi %i, %x {loopschedule.operator = @add_comb} : i32
    %b = arith.addi %a, %y {loopschedule.operator = @add_comb} : i32
    %m = arith.muli %i, %y {loopschedule.operator = @mul_l1, loopschedule.together = "g"} : i32
    %n = arith.muli %b, %y {loopschedule.operator = @mul_l1, loopschedule.together = "g"} : i32
    %s = arith.addi %m, %n {loopschedule.operator = @add_comb} : i32
    %next = arith.addi %i, %c1 {loopschedule.operator = @add_comb} : i32
    scf.yield %next, %s : i32, i32
  } attributes {hls.pipeline, loopschedule.trip_count = 16 : i64}
  return %r#1 : i32
}

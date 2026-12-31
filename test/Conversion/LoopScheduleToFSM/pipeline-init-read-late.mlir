// RUN: amc-opt --lower-loopschedule-to-fsm %s | FileCheck %s

// `%c` is updated by a multiply that starts in stage 0 and takes four cycles,
// and read in stage 3, the last that sees the old value. The first iteration
// has to read the init there: the flag that selects it goes down with stage 3
// and not with stage 0, where the update is.

oplib.library @lib {
  oplib.operator @mul_i32_l4 latency<4>, incDelay<5.000000e-01>, outDelay<5.000000e-01> {
    oplib.target @arith_muli_i32(%arg0: i32, %arg1: i32) -> i32 {
      %0 = oplib.operation "arith.muli"(%arg0, %arg1 : i32, i32) : i32
      oplib.output %0 : i32
    }
    oplib.hw_match(@arith_muli_i32 : (i32, i32) -> i32) produce (clk %clk : i1, reset %rst : i1, ce %ce : i1, in %arg0 : i32, in %arg1 : i32) {
      %0 = oplib.hw_instance "mul_inst" @int_mul_pipe_i32_l4(clk: %clk : i1, reset: %rst : i1, ce: %ce : i1, lhs: %arg0 : i32, rhs: %arg1 : i32) -> (out: i32)
      oplib.hw_return %0 : i32
    }
  }
}

hw.module.extern @int_mul_pipe_i32_l4(in %clk : i1 {oplib.clock}, in %reset : i1 {oplib.reset}, in %ce : i1 {oplib.enable}, in %lhs : i32 {oplib.operand = 0 : i32}, in %rhs : i32 {oplib.operand = 1 : i32}, out out : i32 {oplib.result = 0 : i32}) attributes {verilogName = "int_mul_pipe_i32_l4"}

// CHECK-LABEL: hw.module @init_read_late
// CHECK-NOT:   first_iter_s0
// CHECK:       %[[FIRST:.+first_iter_s3]] = seq.compreg
// CHECK:       comb.mux %[[FIRST]], %{{.*}}, %mul_inst_0.out : i32
loopschedule.func_sequential @init_read_late(%n: i32) -> i32
      attributes {oplib.library = @lib, top} {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %h = loopschedule.frame -> (!loopschedule.handle) {
    %l = loopschedule.at 0 -> !loopschedule.handle {
      %launch = loopschedule.launch : !loopschedule.handle {
        %pip:3 = loopschedule.pipeline II = 1 iter_args(%i = %c0, %c = %c4, %acc = %c0) : (i32, i32, i32) -> (i32, i32, i32) {
          %s0:4 = loopschedule.at 0 -> (i32, i32, i32, i1) {
            %cond = arith.cmpi slt, %i, %n : i32
            %next = arith.addi %i, %c1 : i32
            %m = arith.muli %i, %i {loopschedule.operator = @mul_i32_l4, loopschedule.binding = 0 : i64} : i32
            loopschedule.iter_arg_update %i = %next : i32
            // (A cast, as where floats are carried as integers, is a wire.)
            %w = arith.bitcast %m : i32 to i32
            loopschedule.iter_arg_update %c = %w : i32
            loopschedule.yield %next, %i, %w, %cond : i32, i32, i32, i1
          }
          %s1 = loopschedule.at 1 -> i32 {
            loopschedule.yield %s0#1 : i32
          }
          %s2 = loopschedule.at 2 -> i32 {
            loopschedule.yield %s1 : i32
          }
          %s3 = loopschedule.at 3 -> i32 {
            %x = arith.addi %s2, %c : i32
            %a = arith.addi %acc, %x : i32
            loopschedule.iter_arg_update %acc = %a : i32
            loopschedule.yield %a : i32
          }
          loopschedule.terminator condition(%s0#3), results(%s0#0, %s0#2, %s3) : i32, i32, i32
        }
        loopschedule.yield %pip#2 : i32
      }
      loopschedule.yield %launch : !loopschedule.handle
    }
    loopschedule.yield %l : !loopschedule.handle
  }
  %result = loopschedule.frame -> (i32) {
    %v = loopschedule.await %h -> i32
    loopschedule.yield %v : i32
  } do (%v: i32) {
    %r = loopschedule.at 0 -> i32 {
      %s = arith.addi %v, %c1 : i32
      loopschedule.yield %s : i32
    }
    loopschedule.yield %r : i32
  }
  loopschedule.return %result : i32
}

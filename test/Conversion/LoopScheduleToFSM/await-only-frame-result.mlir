// RUN: amc-opt --lower-loopschedule-to-fsm %s | FileCheck %s

// A frame that only awaits gets no state, so nothing would ever load a
// register for its result: it hands on the awaited value, which is held
// where it comes from. (The register it had stayed zero.)

// CHECK-LABEL: hw.module @hands_on
// CHECK-NOT:   hands_on_frame1_result
// CHECK:       hands_on_frame2_result_0 = seq.compreg.ce
// CHECK-NOT:   hands_on_frame1_result
// CHECK:       fsm.machine @hands_on_fsm
// CHECK:       fsm.state @FRAME_0
// CHECK-NOT:   fsm.state @FRAME_1
// CHECK:       fsm.state @FRAME_2
loopschedule.func_sequential @hands_on(%n: i32) -> i32 attributes {top} {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %h = loopschedule.frame -> (!loopschedule.handle) {
    %l = loopschedule.at 0 -> !loopschedule.handle {
      %launch = loopschedule.launch : !loopschedule.handle {
        %pip:2 = loopschedule.pipeline II = 1 iter_args(%i = %c0, %acc = %c0) : (i32, i32) -> (i32, i32) {
          %r:3 = loopschedule.at 0 -> (i32, i32, i1) {
            %cond = arith.cmpi slt, %i, %n : i32
            %next = arith.addi %i, %c1 : i32
            %sum = arith.addi %acc, %i : i32
            loopschedule.iter_arg_update %i = %next : i32
            loopschedule.iter_arg_update %acc = %sum : i32
            loopschedule.yield %next, %sum, %cond : i32, i32, i1
          }
          loopschedule.terminator condition(%r#2), results(%r#0, %r#1) : i32, i32
        }
        loopschedule.yield %pip#1 : i32
      }
      loopschedule.yield %launch : !loopschedule.handle
    }
    loopschedule.yield %l : !loopschedule.handle
  }
  %v = loopschedule.frame -> (i32) await {
    %a = loopschedule.await %h -> i32
    loopschedule.yield %a : i32
  }
  %result = loopschedule.frame -> (i32) {
    %r = loopschedule.at 0 -> i32 {
      %s = arith.addi %v, %c1 : i32
      loopschedule.yield %s : i32
    }
    loopschedule.yield %r : i32
  }
  loopschedule.return %result : i32
}

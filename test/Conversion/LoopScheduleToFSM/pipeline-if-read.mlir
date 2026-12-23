// RUN: amc-opt --lower-loopschedule-to-fsm %s | FileCheck %s

// A read in an `if` of a pipeline answers a cycle after it asks, as any does.
// What the `if` yields of it is that answer, and has no register of its stage:
// that would take what the read before gave.

// CHECK-LABEL: hw.module @if_read
// CHECK:       %[[READ:.+]] = seq.read
// CHECK-NOT:   seq.compreg.ce {{.*}} %[[READ]],
// CHECK:       arith.addi %[[READ]], %c1_i32
// CHECK-LABEL: fsm.machine @if_read_fsm
loopschedule.func_sequential @if_read() {
  %c0 = arith.constant 0 : i4
  %c1 = arith.constant 1 : i4
  %c2 = arith.constant 2 : i4
  %c8 = arith.constant 8 : i4
  %one = arith.constant 1 : i32
  %m = memref.alloc() : memref<8xi32>
  %h = loopschedule.frame -> (!loopschedule.handle) {
    %a = loopschedule.at 0 -> !loopschedule.handle {
      %l = loopschedule.launch : !loopschedule.handle {
        loopschedule.pipeline II = 2 trip_count = 8 iter_args(%i = %c0) : (i4) -> () {
          %s:4 = loopschedule.at 0 -> (i32, i1, i4, i1) {
            %cond = arith.cmpi ult, %i, %c8 : i4
            %odd = arith.cmpi uge, %i, %c2 : i4
            %x = loopschedule.if %odd -> (i32) {
              %at = arith.trunci %i : i4 to i3
              %v = loopschedule.load %m[%at : i3] : memref<8xi32>
              loopschedule.yield %v : i32
            }
            %next = arith.addi %i, %c1 : i4
            loopschedule.yield %x, %odd, %next, %cond : i32, i1, i4, i1
          }
          loopschedule.at 1 {
            loopschedule.if %s#1 {
              %y = arith.addi %s#0, %one : i32
              %at = arith.trunci %c0 : i4 to i3
              loopschedule.store %y, %m[%at : i3] : memref<8xi32>
            }
            loopschedule.iter_arg_update %i = %s#2 : i4
          }
          loopschedule.terminator condition(%s#3), results()
        }
      }
      loopschedule.yield %l : !loopschedule.handle
    }
    loopschedule.yield %a : !loopschedule.handle
  }
  loopschedule.frame await {
    loopschedule.await %h
  }
  loopschedule.return
}

// RUN: amc-opt --pass-pipeline="builtin.module(operator-allocation{target-device=xcv80},func.func(mark-memory-accesses,construct-memory-dependencies,convert-memref-to-loopschedule,index-removal),convert-scf-to-loopschedule,lower-loopschedule-to-fsm)" %s | FileCheck %s

// The outer loop carries the sum of the loop inside, and stores after that loop
// ends, in a frame of its own. When the outer loop advances the sum is in its
// register: the next `%c` is that, and not the wire into it, which has the last
// word added once more.

// CHECK-LABEL: hw.module @sum_carried
// CHECK-DAG:     %[[SUM:loop0_loop1_iter_arg_1]] = seq.compreg.ce
// CHECK-DAG:     comb.mux %{{.+}}, %c1_i32{{.*}}, %[[SUM]] : i32
func.func @sum_carried(%A: memref<8xi32>, %B: memref<8xi32>) attributes {top} {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %res:2 = scf.while (%i = %c0, %c = %c1) : (i32, i32) -> (i32, i32) {
    %cond = arith.cmpi slt, %i, %c8 : i32
    scf.condition(%cond) %i, %c : i32, i32
  } do {
  ^bb0(%i: i32, %c: i32):
    %idx = arith.index_cast %i : i32 to index
    %in:2 = scf.while (%j = %c0, %s = %c0) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %j, %c8 : i32
      scf.condition(%cond) %j, %s : i32, i32
    } do {
    ^bb0(%j: i32, %s: i32):
      %jdx = arith.index_cast %j : i32 to index
      %a = memref.load %A[%jdx] : memref<8xi32>
      %ns = arith.addi %s, %a : i32
      %nj = arith.addi %j, %c1 : i32
      scf.yield %nj, %ns : i32, i32
    }
    %t = arith.addi %in#1, %c : i32
    memref.store %t, %B[%idx] : memref<8xi32>
    %ni = arith.addi %i, %c1 : i32
    scf.yield %ni, %in#1 : i32, i32
  }
  return
}

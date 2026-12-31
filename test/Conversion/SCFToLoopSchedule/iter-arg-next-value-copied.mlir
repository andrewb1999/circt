// RUN: circt-opt --pass-pipeline="builtin.module(func.func(mark-memory-accesses,construct-memory-dependencies,convert-memref-to-loopschedule,index-removal),convert-scf-to-loopschedule)" %s | FileCheck %s

// Next values of iter args that the loop's body does not compute itself, or
// that a loop inside does. The yield takes a same-type bitcast of them, a
// wire, which is scheduled after the iter arg's readers and may be a result of
// the loop. (These crashed, had no schedule, or were updated too early.)

// A value from outside, in a pipeline and in a sequential loop; also read after
// the loop.
// CHECK-LABEL: loopschedule.func_sequential @from_outside_pipelined
// CHECK:         loopschedule.pipeline {{.*}}iter_args(%{{.+}} = %{{.+}}, %[[C:.+]] = %{{.+}})
// CHECK:           %[[X:.+]] = arith.bitcast %arg0 : i32 to i32
// CHECK:           loopschedule.iter_arg_update %[[C]] = %[[X]] : i32
func.func @from_outside_pipelined(%x: i32, %A: memref<8xi32>) -> i32 attributes {top} {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %res:2 = scf.while (%i = %c0, %c = %c1) : (i32, i32) -> (i32, i32) {
    %cond = arith.cmpi slt, %i, %c8 : i32
    scf.condition(%cond) %i, %c : i32, i32
  } do {
  ^bb0(%i: i32, %c: i32):
    %idx = arith.index_cast %i : i32 to index
    memref.store %c, %A[%idx] : memref<8xi32>
    %ni = arith.addi %i, %c1 : i32
    scf.yield %ni, %x : i32, i32
  } attributes {hls.pipeline, II = 1 : i64}
  return %res#1 : i32
}

// CHECK-LABEL: loopschedule.func_sequential @from_outside
// CHECK:         loopschedule.sequential {{.*}}iter_args(%{{.+}} = %{{.+}}, %[[C:.+]] = %{{.+}})
// CHECK:           %[[X:.+]] = arith.bitcast %arg0 : i32 to i32
// CHECK:           loopschedule.iter_arg_update %[[C]] = %[[X]] : i32
func.func @from_outside(%x: i32, %A: memref<8xi32>) -> i32 attributes {top} {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %res:2 = scf.while (%i = %c0, %c = %c1) : (i32, i32) -> (i32, i32) {
    %cond = arith.cmpi slt, %i, %c8 : i32
    scf.condition(%cond) %i, %c : i32, i32
  } do {
  ^bb0(%i: i32, %c: i32):
    %idx = arith.index_cast %i : i32 to index
    memref.store %c, %A[%idx] : memref<8xi32>
    %ni = arith.addi %i, %c1 : i32
    scf.yield %ni, %x : i32, i32
  }
  return %res#1 : i32
}

// What the loop inside computes is `c`'s next value, and `c`'s old one is
// stored after that loop, with it: the update is a copy after the store's read.
// `d` takes `c`, and the loop inside reads `d` to its end.
// CHECK-LABEL: loopschedule.func_sequential @loop_inside
// CHECK:         loopschedule.sequential {{.*}}iter_args(%{{.+}} = %{{.+}}, %[[C:.+]] = %{{.+}}, %[[D:.+]] = %{{.+}})
// CHECK:           loopschedule.frame
// CHECK-NOT:       iter_arg_update %[[D]]
// CHECK:           loopschedule.await
// CHECK:           } do (%[[S:.+]]: i32) {
// CHECK-DAG:         arith.addi %[[S]], %[[C]] : i32
// CHECK-DAG:         %[[D1:.+]] = arith.bitcast %[[C]] : i32 to i32
// CHECK-DAG:         %[[C1:.+]] = arith.bitcast %[[S]] : i32 to i32
// CHECK-DAG:         loopschedule.iter_arg_update %[[D]] = %[[D1]] : i32
// CHECK-DAG:         loopschedule.iter_arg_update %[[C]] = %[[C1]] : i32
func.func @loop_inside(%A: memref<8xi32>, %B: memref<8xi32>) attributes {top} {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %res:3 = scf.while (%i = %c0, %c = %c1, %d = %c1) : (i32, i32, i32) -> (i32, i32, i32) {
    %cond = arith.cmpi slt, %i, %c8 : i32
    scf.condition(%cond) %i, %c, %d : i32, i32, i32
  } do {
  ^bb0(%i: i32, %c: i32, %d: i32):
    %idx = arith.index_cast %i : i32 to index
    %in:2 = scf.while (%j = %c0, %s = %c0) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %j, %c8 : i32
      scf.condition(%cond) %j, %s : i32, i32
    } do {
    ^bb0(%j: i32, %s: i32):
      %jdx = arith.index_cast %j : i32 to index
      %a = memref.load %A[%jdx] : memref<8xi32>
      %ad = arith.addi %a, %d : i32
      %ns = arith.addi %s, %ad : i32
      %nj = arith.addi %j, %c1 : i32
      scf.yield %nj, %ns : i32, i32
    }
    %t = arith.addi %in#1, %c : i32
    memref.store %t, %B[%idx] : memref<8xi32>
    %ni = arith.addi %i, %c1 : i32
    scf.yield %ni, %in#1, %c : i32, i32, i32
  }
  return
}

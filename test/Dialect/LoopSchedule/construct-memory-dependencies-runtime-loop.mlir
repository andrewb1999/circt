// RUN: circt-opt %s --pass-pipeline="builtin.module(func.func(mark-memory-accesses,construct-memory-dependencies))" | FileCheck %s

// The loop around both accesses has bounds that are not affine. Their index is
// the same in each of its iterations, so it carries a dependence between them.
// CHECK-LABEL: loopschedule.dependencies @sum_deps
// CHECK:         loopschedule.depends_on "load0" {
// CHECK-NEXT:      loopschedule.access "store0" dist<1>
// CHECK:         loopschedule.depends_on "store0" {
// CHECK-NEXT:      loopschedule.access "load0"
func.func @sum(%n: index, %y: memref<8xi32>, %x: i32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  affine.for %i = 0 to 8 {
    scf.for %k = %c0 to %n step %c1 {
      %a = affine.load %y[%i] : memref<8xi32>
      %b = arith.addi %a, %x : i32
      affine.store %b, %y[%i] : memref<8xi32>
    }
  }
  return
}

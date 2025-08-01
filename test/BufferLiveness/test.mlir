module {
  // =================================================================
  // Функция 1: Простой случай без пересечения интервалов жизни
  // =================================================================
  func.func @simple_no_overlap() {
    %c0 = arith.constant 0 : index
    %f0 = arith.constant 0.0 : f32

    %buf1 = memref.alloc() : memref<10xf32>
    memref.store %f0, %buf1[%c0] : memref<10xf32>
    memref.dealloc %buf1 : memref<10xf32>

    %buf2 = memref.alloc() : memref<10xf32>
    memref.store %f0, %buf2[%c0] : memref<10xf32>
    memref.dealloc %buf2 : memref<10xf32>

    return
  }

  // =================================================================
  // Функция 2: Простой случай с пересечением интервалов жизни
  // =================================================================
  func.func @simple_overlap() {
    %c0 = arith.constant 0 : index
    %f0 = arith.constant 0.0 : f32

    %buf1 = memref.alloc() : memref<10xf32>
    %buf2 = memref.alloc() : memref<20xf32>

    memref.store %f0, %buf1[%c0] : memref<10xf32>
    memref.store %f0, %buf2[%c0] : memref<20xf32>

    memref.dealloc %buf1 : memref<10xf32>
    memref.dealloc %buf2 : memref<20xf32>

    return
  }

  // =================================================================
  // Функция 3: Ветвление без пересечения интервалов жизни
  // =================================================================
  func.func @branching_no_overlap(%cond: i1) {
    %c0 = arith.constant 0 : index
    %f0 = arith.constant 0.0 : f32

    scf.if %cond {
      %buf_true = memref.alloc() : memref<10xf32>
      memref.store %f0, %buf_true[%c0] : memref<10xf32>
      memref.dealloc %buf_true : memref<10xf32>
    } else {
      %buf_false = memref.alloc() : memref<10xf32>
      memref.store %f0, %buf_false[%c0] : memref<10xf32>
      memref.dealloc %buf_false : memref<10xf32>
    }

    return
  }

  // =================================================================
  // Функция 4: Использование буферов в цикле
  // =================================================================
  func.func @loop_carried_dependency() {
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %c1 = arith.constant 1 : index
    %f1 = arith.constant 1.0 : f32

    %buf_outer = memref.alloc() : memref<10xf32>

    scf.for %iv = %c0 to %c10 step %c1 {
      %buf_inner = memref.alloc() : memref<5xf32>
      memref.store %f1, %buf_inner[%c0] : memref<5xf32>
      %val = memref.load %buf_inner[%c0] : memref<5xf32>
      memref.store %val, %buf_outer[%iv] : memref<10xf32>
      memref.dealloc %buf_inner : memref<5xf32>
    }

    memref.dealloc %buf_outer : memref<10xf32>
    return
  }

  // =================================================================
  // Функция 5: Псевдоним через memref.subview
  // =================================================================
  func.func @alias_subview() {
    %c0 = arith.constant 0 : index
    %f0 = arith.constant 0.0 : f32

    %buf = memref.alloc() : memref<10xf32>
    %subview = memref.subview %buf[%c0] [5] [1] : memref<10xf32> to memref<5xf32, strided<[1], offset: ?>>

    %another_buf = memref.alloc() : memref<10xf32>
    
    memref.store %f0, %subview[%c0] : memref<5xf32, strided<[1], offset: ?>>
    memref.store %f0, %another_buf[%c0] : memref<10xf32>
    
    memref.dealloc %another_buf : memref<10xf32>
    memref.dealloc %buf : memref<10xf32>

    return
  }

  // =================================================================
  // Функция 6: Псевдоним через memref.cast
  // =================================================================
  func.func @alias_cast() {
    %c0 = arith.constant 0 : index
    %f0 = arith.constant 0.0 : f32
    
    %buf = memref.alloc() : memref<10x20xf32>
    %casted_buf = memref.collapse_shape %buf [[0, 1]] : memref<10x20xf32> into memref<200xf32>

    %another_buf = memref.alloc() : memref<10xf32>

    memref.store %f0, %casted_buf[%c0] : memref<200xf32>
    memref.store %f0, %another_buf[%c0] : memref<10xf32>

    memref.dealloc %another_buf : memref<10xf32>
    memref.dealloc %buf : memref<10x20xf32>

    return
  }

  // =================================================================
  // Функция 7: Межпроцедурный анализ
  // =================================================================
  func.func @caller() {
    %c0 = arith.constant 0 : index
    %f0 = arith.constant 0.0 : f32
    %buf = memref.alloc() : memref<10xf32>

    %local_buf = memref.alloc() : memref<5xf32>
    memref.store %f0, %local_buf[%c0] : memref<5xf32>
    
    func.call @callee(%buf) : (memref<10xf32>) -> ()
    
    memref.dealloc %local_buf : memref<5xf32>
    memref.dealloc %buf : memref<10xf32>
    return
  }
  
  // Вспомогательная функция для @caller
  func.func @callee(%arg: memref<10xf32>) {
    %c0 = arith.constant 0 : index
    %f1 = arith.constant 1.0 : f32
    
    memref.store %f1, %arg[%c0] : memref<10xf32>
    return
  }

  // =================================================================
  // Функция 8: Сложный поток управления 1
  // =================================================================
  func.func @complex_control_flow_1(%cond: i1) {
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %c1 = arith.constant 1 : index
    %f0 = arith.constant 0.0 : f32

    %buf_A = memref.alloc() : memref<10xf32>

    scf.for %iv = %c0 to %c10 step %c1 {
      %buf_C = memref.alloc() : memref<5xf32>
      memref.store %f0, %buf_C[%c0] : memref<5xf32>

      scf.if %cond {
        %buf_B = memref.alloc() : memref<20xf32>
        memref.store %f0, %buf_A[%iv] : memref<10xf32>
        memref.store %f0, %buf_B[%c0] : memref<20xf32>
        memref.dealloc %buf_B : memref<20xf32>
      }

      memref.dealloc %buf_C : memref<5xf32>
    }

    memref.dealloc %buf_A : memref<10xf32>
    return
  }

  // =================================================================
  // Функция 9: Сложный поток управления 2
  // =================================================================
  func.func @complex_control_flow_2(%cond: i1) {
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %c1 = arith.constant 1 : index
    %f0 = arith.constant 0.0 : f32

    %buf_A = memref.alloc() : memref<10xf32>

    scf.for %iv = %c0 to %c10 step %c1 {
      %buf_C = memref.alloc() : memref<5xf32>
      memref.store %f0, %buf_C[%c0] : memref<5xf32>

      scf.if %cond {
        %buf_B = memref.alloc() : memref<20xf32>
        memref.store %f0, %buf_A[%iv] : memref<10xf32>
        memref.store %f0, %buf_B[%c0] : memref<20xf32>
        memref.store %f0, %buf_C[%c0] : memref<5xf32>
        memref.dealloc %buf_B : memref<20xf32>
      }

      memref.dealloc %buf_C : memref<5xf32>
    }

    memref.dealloc %buf_A : memref<10xf32>
    return
  }
}
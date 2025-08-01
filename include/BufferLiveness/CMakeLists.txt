set(LLVM_TARGET_DEFINITIONS BufferLivenessPass.td)
mlir_tablegen(BufferLivenessPass.h.inc --gen-pass-decls)
add_public_tablegen_target(MLIRBufferLivenessPassIncGen)

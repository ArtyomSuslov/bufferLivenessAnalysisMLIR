add_llvm_library(BufferLivenessPlugin
        # BUILDTREE_ONLY is only for testing purposes
        MODULE BUILDTREE_ONLY
        buffer-liveness-plugin.cpp

        DEPENDS
        MLIRBufferLiveness
        PLUGIN_TOOL
        mlir-opt

        LINK_LIBS
        MLIRBufferLiveness
        )
target_include_directories(
        BufferLivenessPlugin
        PRIVATE
        "${BUFFER_LIVENESS_BINARY_DIR}/include"
)

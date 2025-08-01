add_mlir_library(MLIRBufferLiveness
        BufferLivenessPass.cpp

        ADDITIONAL_HEADER_DIRS
        ${PROJECT_SOURCE_DIR}/include/BufferLiveness

        DEPENDS
        MLIRBufferLivenessPassIncGen

        LINK_LIBS PUBLIC
        MLIRIR
        MLIRInferTypeOpInterface
        MLIRFuncDialect
        )

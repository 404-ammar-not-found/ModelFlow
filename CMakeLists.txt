cmake_minimum_required(VERSION 3.16)
project(ModelFlow LANGUAGES CXX)

option(MODELFLOW_USE_SENTENCEPIECE "Enable SentencePiece token counting" ON)

add_library(modelflow_classifier
    modelflow/classifier/code_block_step.cpp
    modelflow/classifier/entropy_step.cpp
    modelflow/classifier/language_detection_step.cpp
    modelflow/classifier/normalizer.cpp
    modelflow/classifier/primary_verb_step.cpp
    modelflow/classifier/prompt_classifier.cpp
    modelflow/classifier/routing_step.cpp
    modelflow/classifier/text_utils.cpp
    modelflow/classifier/token_count_step.cpp
    modelflow/classifier/traceback_step.cpp
)

target_include_directories(modelflow_classifier
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_features(modelflow_classifier PUBLIC cxx_std_17)

if(MODELFLOW_USE_SENTENCEPIECE)
    find_package(SentencePiece QUIET)
    if(SentencePiece_FOUND)
        target_compile_definitions(modelflow_classifier PRIVATE MODEL_FLOW_USE_SENTENCEPIECE)
        target_link_libraries(modelflow_classifier PRIVATE SentencePiece::sentencepiece)
    else()
        message(WARNING "SentencePiece not found; using whitespace fallback tokenizer.")
    endif()
endif()

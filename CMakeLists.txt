cmake_minimum_required(VERSION 3.10)

project(mini_infer)

add_library(mini_infer_core
    src/tensor.cpp
    src/linear.cpp
    src/sequential.cpp
    src/model_loader.cpp
    src/load.cpp
)
target_include_directories(mini_infer_core PUBLIC include)

add_executable(sequential_test
    tests/sequential_test.cpp
)
target_link_libraries(sequential_test mini_infer_core)

add_executable(load_test
    tests/load_test.cpp
)
target_link_libraries(load_test mini_infer_core)

add_executable(model_test
    tests/model_test.cpp
)
target_link_libraries(model_test mini_infer_core)
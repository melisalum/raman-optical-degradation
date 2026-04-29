cmake_minimum_required(VERSION 3.12)
project(raman_optical_degradation_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(raman_core
    src/Spectrum.cpp
    src/CsvLoader.cpp
    src/Preprocessing.cpp
    src/OpticalDegradation.cpp
    src/Classifier.cpp
    src/Evaluation.cpp
    src/Metrics.cpp
    src/Logger.cpp
)

target_include_directories(raman_core PUBLIC include)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(raman_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(raman_cpp_pipeline src/main.cpp)
target_link_libraries(raman_cpp_pipeline PRIVATE raman_core)

enable_testing()

add_executable(test_csv_loader tests/test_csv_loader.cpp)
target_link_libraries(test_csv_loader PRIVATE raman_core)
add_test(NAME test_csv_loader COMMAND test_csv_loader)

add_executable(test_preprocessing tests/test_preprocessing.cpp)
target_link_libraries(test_preprocessing PRIVATE raman_core)
add_test(NAME test_preprocessing COMMAND test_preprocessing)

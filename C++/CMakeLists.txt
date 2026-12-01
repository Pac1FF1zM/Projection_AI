cmake_minimum_required(VERSION 3.16)
project(projection_ai CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Без Release код в разы медленнее. Это самая дешёвая оптимизация.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio highgui dnn)
find_package(Threads REQUIRED)

add_executable(projection_ai main.cpp)
target_link_libraries(projection_ai PRIVATE ${OpenCV_LIBS} Threads::Threads)

if(APPLE)
  target_link_libraries(projection_ai PRIVATE "-framework ApplicationServices")
endif()

if(MSVC)
  target_compile_options(projection_ai PRIVATE /W3 /utf-8)
else()
  target_compile_options(projection_ai PRIVATE -Wall -Wextra)
endif()

# Автотесты постобработки: cmake --build build --target test_postprocess && ./build/test_postprocess
add_executable(test_postprocess tests/test_postprocess.cpp)
target_link_libraries(test_postprocess PRIVATE ${OpenCV_LIBS} Threads::Threads)
if(APPLE)
  target_link_libraries(test_postprocess PRIVATE "-framework ApplicationServices")
endif()

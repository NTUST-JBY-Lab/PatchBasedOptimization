cmake_minimum_required(VERSION 3.21)
project(pbo_texture LANGUAGES CXX)

# Optional CUDA backend (--device cuda). Built automatically when a CUDA toolkit is found.
option(PBO_WITH_CUDA "Build the CUDA (GPU) backend if a CUDA toolkit is found" ON)
if(PBO_WITH_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      # Code for every major GPU generation; set e.g. -DCMAKE_CUDA_ARCHITECTURES=86 to build faster for one GPU.
      if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.23)
        set(CMAKE_CUDA_ARCHITECTURES all-major)
      else()
        set(CMAKE_CUDA_ARCHITECTURES 61 75 86)
      endif()
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(PBO_CUDA ON)
    message(STATUS "pbo: CUDA backend enabled (${CMAKE_CUDA_COMPILER_VERSION}, architectures ${CMAKE_CUDA_ARCHITECTURES})")
  else()
    message(STATUS "pbo: no CUDA toolkit found, building the CPU version only")
  endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- dependencies (vcpkg manifest: vcpkg.json) ----
find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(embree 4 CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(tinyobjloader CONFIG REQUIRED)
find_package(CLI11 CONFIG REQUIRED)
find_package(OpenMP)
find_path(HAPPLY_INCLUDE_DIR "happly.h" REQUIRED)

# xatlas (UV atlas generation) is not packaged in vcpkg -> FetchContent.
# SOURCE_SUBDIR points to a folder without CMakeLists.txt, so only the sources are downloaded.
include(FetchContent)
FetchContent_Declare(xatlas
  GIT_REPOSITORY https://github.com/jpcy/xatlas.git
  GIT_TAG        f700c7790aaa030e794b52ba7791a05c085faf0c
  SOURCE_SUBDIR  _no_cmake_)
FetchContent_MakeAvailable(xatlas)
add_library(xatlas STATIC ${xatlas_SOURCE_DIR}/source/xatlas/xatlas.cpp)
target_include_directories(xatlas PUBLIC ${xatlas_SOURCE_DIR}/source/xatlas)

# ---- common library ----
add_library(pbo_core STATIC
  src/camera.cpp
  src/mesh_io.cpp
  src/raycast.cpp
  src/patchmatch.cpp
  src/pbo.cpp
  src/pbo_backend_emu.cpp
  src/texture_atlas.cpp)
if(PBO_CUDA)
  target_sources(pbo_core PRIVATE src/pbo_cuda.cu)
  target_compile_definitions(pbo_core PUBLIC PBO_HAVE_CUDA)
  target_link_libraries(pbo_core PUBLIC CUDA::cudart)
endif()
target_include_directories(pbo_core PUBLIC src ${HAPPLY_INCLUDE_DIR})
target_link_libraries(pbo_core PUBLIC
  ${OpenCV_LIBS} embree Eigen3::Eigen tinyobjloader::tinyobjloader xatlas)
if(OpenMP_CXX_FOUND)
  target_link_libraries(pbo_core PUBLIC OpenMP::OpenMP_CXX)
endif()
if(MSVC)
  target_compile_options(pbo_core PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/utf-8 /bigobj>
                                        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
  target_compile_definitions(pbo_core PUBLIC NOMINMAX _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
endif()

add_executable(pbo_texture src/main.cpp)
target_link_libraries(pbo_texture PRIVATE pbo_core CLI11::CLI11)

# Small helper: render a textured OBJ from a .cam viewpoint (for checking results).
add_executable(pbo_render src/render_main.cpp)
target_link_libraries(pbo_render PRIVATE pbo_core CLI11::CLI11)

if(WIN32)
  # UTF-8 code page so that non-ASCII paths work (see src/utf8.manifest).
  target_sources(pbo_texture PRIVATE src/utf8.manifest)
  target_sources(pbo_render PRIVATE src/utf8.manifest)
endif()

install(TARGETS pbo_texture pbo_render RUNTIME DESTINATION bin)

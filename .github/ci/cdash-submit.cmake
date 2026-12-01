# Report the build of a GitHub Actions job to CDash (slicer.cdash.org,
# SlicerPreview), in a track of its own so that it is never mistaken for a
# build of the extensions factory.
#
#   ctest -S cdash-submit.cmake
#
# Runs on the trees the job has already configured and built: re-runs the
# configure (from the cache) and the build (a no-op when up to date, so the
# compile warnings of the job itself are not repeated here), runs the tests
# of the inner build, and submits. Reads from the environment:
#   SLICER_ROOT, CDASH_BUILD_NAME, CDASH_SITE, CDASH_NOTES (a file),
#   SLICER_BUILD_TYPE, SLICER_PARALLEL
# The source directory, the generator and its platform are taken from the
# build tree's cache, so that the configure matches the one the job ran
# (Ninja on Linux and macOS, Visual Studio on Windows).

file(TO_CMAKE_PATH "$ENV{SLICER_ROOT}/ext-build" CTEST_BINARY_DIRECTORY)
file(TO_CMAKE_PATH "$ENV{CDASH_NOTES}" CTEST_NOTES_FILES)
foreach(_var CMAKE_HOME_DIRECTORY CMAKE_GENERATOR CMAKE_GENERATOR_PLATFORM)
  file(STRINGS "${CTEST_BINARY_DIRECTORY}/CMakeCache.txt" _line REGEX "^${_var}:[A-Z]+=")
  string(REGEX REPLACE "^[^=]*=" "" ${_var} "${_line}")
endforeach()
set(CTEST_SOURCE_DIRECTORY "${CMAKE_HOME_DIRECTORY}")
set(CTEST_CMAKE_GENERATOR "${CMAKE_GENERATOR}")
if(CMAKE_GENERATOR_PLATFORM)
  set(CTEST_CMAKE_GENERATOR_PLATFORM "${CMAKE_GENERATOR_PLATFORM}")
endif()
set(CTEST_SITE "$ENV{CDASH_SITE}")
set(CTEST_BUILD_NAME "$ENV{CDASH_BUILD_NAME}")
set(CTEST_BUILD_CONFIGURATION "$ENV{SLICER_BUILD_TYPE}")
# The configuration the tests of a multi-configuration generator run in.
set(CTEST_CONFIGURATION_TYPE "$ENV{SLICER_BUILD_TYPE}")
set(CTEST_SUBMIT_URL "https://slicer.cdash.org/submit.php?project=SlicerPreview")
message("source ${CTEST_SOURCE_DIRECTORY}, build ${CTEST_BINARY_DIRECTORY}, generator ${CTEST_CMAKE_GENERATOR} ${CTEST_CMAKE_GENERATOR_PLATFORM}, ${CTEST_BUILD_CONFIGURATION}")

ctest_start(Experimental TRACK "Extensions-GitHubActions")
ctest_configure(RETURN_VALUE configure_rv)
ctest_build(RETURN_VALUE build_rv NUMBER_ERRORS build_errors)
set(_parallel 1)
if(DEFINED ENV{SLICER_PARALLEL})
  set(_parallel "$ENV{SLICER_PARALLEL}")
endif()
ctest_test(BUILD "${CTEST_BINARY_DIRECTORY}/inner-build" PARALLEL_LEVEL ${_parallel} RETURN_VALUE test_rv)
ctest_submit(RETURN_VALUE submit_rv BUILD_ID cdash_build_id)

message("configure=${configure_rv} build=${build_rv} (${build_errors} errors) test=${test_rv} submit=${submit_rv} buildid=${cdash_build_id}")
if(NOT submit_rv EQUAL 0)
  message(FATAL_ERROR "CDash submission failed")
endif()
if(cdash_build_id)
  message("CDash: https://slicer.cdash.org/build/${cdash_build_id}")
endif()

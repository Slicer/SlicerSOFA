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
#   SLICER_BUILD_TYPE, CMAKE_GENERATOR (default Ninja)

set(CTEST_SOURCE_DIRECTORY "$ENV{GITHUB_WORKSPACE}")
set(CTEST_BINARY_DIRECTORY "$ENV{SLICER_ROOT}/ext-build")
set(CTEST_SITE "$ENV{CDASH_SITE}")
set(CTEST_BUILD_NAME "$ENV{CDASH_BUILD_NAME}")
set(CTEST_BUILD_CONFIGURATION "$ENV{SLICER_BUILD_TYPE}")
if(DEFINED ENV{CMAKE_GENERATOR})
  set(CTEST_CMAKE_GENERATOR "$ENV{CMAKE_GENERATOR}")
else()
  set(CTEST_CMAKE_GENERATOR "Ninja")
endif()
set(CTEST_SUBMIT_URL "https://slicer.cdash.org/submit.php?project=SlicerPreview")
set(CTEST_NOTES_FILES "$ENV{CDASH_NOTES}")

ctest_start(Experimental TRACK "Extensions-GitHubActions")
ctest_configure(RETURN_VALUE configure_rv)
ctest_build(RETURN_VALUE build_rv NUMBER_ERRORS build_errors)
ctest_test(BUILD "${CTEST_BINARY_DIRECTORY}/inner-build" RETURN_VALUE test_rv)
ctest_submit(RETURN_VALUE submit_rv BUILD_ID cdash_build_id)

message("configure=${configure_rv} build=${build_rv} (${build_errors} errors) test=${test_rv} submit=${submit_rv} buildid=${cdash_build_id}")
if(NOT submit_rv EQUAL 0)
  message(FATAL_ERROR "CDash submission failed")
endif()
if(cdash_build_id)
  message("CDash: https://slicer.cdash.org/build/${cdash_build_id}")
endif()

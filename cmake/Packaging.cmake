install(FILES docs/native-package.md
        DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/fixed-dock"
        RENAME README.md)
install(FILES benchmarks/structures/3PTB.cif benchmarks/components/BEN.cif
        DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/fixed-dock/examples")
install(FILES benchmarks/weights/pb-pairwise.fdweights benchmarks/weights/casf-two-range.fdweights
              benchmarks/weights/pose-pool.fdpose
        DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/fixed-dock/weights")

set(CPACK_GENERATOR TGZ)
set(CPACK_PACKAGE_NAME docking)
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Docking native CPU research engine")
set(CPACK_PACKAGE_HOMEPAGE_URL "https://github.com/slavanaprienko/docking")
set(CPACK_PACKAGE_FILE_NAME "docking-native-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
set(CPACK_PACKAGE_CHECKSUM SHA256)
set(CPACK_POST_BUILD_SCRIPTS "${CMAKE_CURRENT_LIST_DIR}/NormalizeArchive.cmake")
include(CPack)

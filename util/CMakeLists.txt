# zen-opt fork: target-based CMake (modernised from the upstream CMake 2.8 file)
install(PROGRAMS qe2respack/qe2respack.py transfer_analysis/tr.py
        calc_w4_gpu.py reduce_eps_gpu.py scan_bands.py tetra_shift.py
        probe_eps_gpu.py probe_subspace.py band_envelope.py update_velocity.py
        project_velocity.py qe_velocity.py qe_extend_bands.py
        DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES nc_ritz.py nc_operator.py product_support.py static_response.py
        passive_response.py DESTINATION ${CMAKE_INSTALL_BINDIR})
if(RESPACK_BUILD_XTAPP)
  add_subdirectory(xtapp2respack)
endif()

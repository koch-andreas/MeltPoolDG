mpdg_setup_serial_unit_tests(
    TEST_SOURCE_FILES
    compressible_flow_kernels.cpp
    darcy_damping_model.cpp
    equation_of_state_01.cpp
    utils_01.cpp
)

mpdg_setup_mpi_unit_tests(
    N_MPI_PROCESSES
    3
    TEST_SOURCE_FILES
    interface_velocity_extension.cpp
)

#include <gtest/gtest.h>

#include <gmock/gmock.h>

#include <deal.II/base/vectorization.h>

#include <meltpooldg/compressible_flow/data_types.hpp>
#include <meltpooldg/compressible_flow/kernels.hpp>
#include <meltpooldg/compressible_flow/material.hpp>
#include <meltpooldg/compressible_flow/multiphase_interface_kernels.hpp>
#include <meltpooldg/compressible_flow/operation_scratch_data.hpp>
#include <meltpooldg/compressible_flow/state_views.hpp>

#include "../test_utils/utils.hpp"

constexpr int dim = 3;

void
set_material_data(MeltPoolDG::CompressibleFlow::MaterialPhaseData<double> &material_data)
{
  material_data.gamma                 = 1.4;
  material_data.dynamic_viscosity     = 1.8e-5;
  material_data.thermal_conductivity  = 0.0257;
  material_data.reference_density     = 1.293;
  material_data.specific_gas_constant = 287.1;
}

TEST(CompressibleFlowKernelsTest, ConvectiveKernel)
{
  using VectorizedArrayType = dealii::VectorizedArray<double>;
  using FluxType            = MeltPoolDG::CompressibleFlow::FluxType<dim, double>;
  using ValueType           = MeltPoolDG::CompressibleFlow::ConservedVariablesType<dim, double>;

  MeltPoolDG::CompressibleFlow::MaterialPhaseData<double> material_data;

  set_material_data(material_data);

  MeltPoolDG::CompressibleFlow::ConvectiveFlux<dim, double> convective_flux(material_data);

  ValueType conserved_variables;
  conserved_variables[0] = VectorizedArrayType(1.293);
  for (unsigned int i = 1; i < dim + 1; i++)
    conserved_variables[i] = VectorizedArrayType(i + 2) * conserved_variables[0];
  conserved_variables[dim + 1] = VectorizedArrayType(20000.0);

  FluxType flux = convective_flux.flux(conserved_variables);

  {
    SCOPED_TRACE("Density flux computation");
    const typename FluxType::value_type expected_density_flux{
      {VectorizedArrayType(3.879), VectorizedArrayType(5.172), VectorizedArrayType(6.465)}};
    MeltPoolDG::TestUtils::expect_double_eq(flux[0], expected_density_flux);
  }

  {
    SCOPED_TRACE("Momentum flux computation (x-direction)");
    const typename FluxType::value_type expected_momentum_x_flux{
      {VectorizedArrayType(7998.7069999999976),
       VectorizedArrayType(15.516),
       VectorizedArrayType(19.395)}};
    MeltPoolDG::TestUtils::expect_double_eq(flux[1], expected_momentum_x_flux);
  }

  {
    SCOPED_TRACE("Momentum flux computation (y-direction)");
    const typename FluxType::value_type expected_momentum_y_flux{
      {VectorizedArrayType(15.516), VectorizedArrayType(8007.758), VectorizedArrayType(25.86)}};
    MeltPoolDG::TestUtils::expect_double_eq(flux[2], expected_momentum_y_flux);
  }

  {
    SCOPED_TRACE("Momentum flux computation (z-direction)");
    const typename FluxType::value_type expected_momentum_z_flux{
      {VectorizedArrayType(19.395), VectorizedArrayType(25.86), VectorizedArrayType(8019.395)}};
    MeltPoolDG::TestUtils::expect_double_eq(flux[3], expected_momentum_z_flux);
  }

  {
    SCOPED_TRACE("Energy flux computation");
    const typename FluxType::value_type expected_energy_flux{{VectorizedArrayType(83961.210),
                                                              VectorizedArrayType(111948.28),
                                                              VectorizedArrayType(139935.35)}};
    MeltPoolDG::TestUtils::expect_double_eq(flux[dim + 1], expected_energy_flux);
  }

  {
    SCOPED_TRACE("Local maximum wave speed computation");
    const VectorizedArrayType local_maximum_wave_speed =
      convective_flux.local_maximum_wave_speed(conserved_variables, 2. * conserved_variables);
    VectorizedArrayType expected_local_maximum_wave_speed(46.631604881874281);
    MeltPoolDG::TestUtils::expect_double_eq(local_maximum_wave_speed,
                                            expected_local_maximum_wave_speed);
  }
}

TEST(CompressibleFlowKernelsTest, ViscousKernel)
{
  using VectorizedArrayType = dealii::VectorizedArray<double>;
  using FluxType            = MeltPoolDG::CompressibleFlow::FluxType<dim, double>;
  using ValueType           = MeltPoolDG::CompressibleFlow::ConservedVariablesType<dim, double>;
  using GradientType = MeltPoolDG::CompressibleFlow::ConservedVariablesGradientType<dim, double>;

  MeltPoolDG::CompressibleFlow::MaterialPhaseData<double> material_data;

  set_material_data(material_data);

  MeltPoolDG::CompressibleFlow::DiffusiveFlux<dim, double> viscous_flux(material_data);

  ValueType conserved_variables;
  conserved_variables[0] = VectorizedArrayType(1.293);
  for (unsigned int i = 1; i < dim + 1; i++)
    conserved_variables[i] = VectorizedArrayType(i + 2) * conserved_variables[0];
  conserved_variables[dim + 1] = VectorizedArrayType(20000.0);

  GradientType grad_conserved_variables;
  for (unsigned int i = 0; i < dim + 2; i++)
    for (unsigned int d = 0; d < dim; d++)
      grad_conserved_variables[i][d] = VectorizedArrayType(0.1 * (i + 1) * (d + 1));

  FluxType flux = viscous_flux.flux(conserved_variables, grad_conserved_variables);

  {
    SCOPED_TRACE("Density flux computation");
    const typename FluxType::value_type expected_density_flux{
      {VectorizedArrayType(0.), VectorizedArrayType(0.), VectorizedArrayType(0.)}};
    MeltPoolDG::TestUtils::expect_double_eq(flux[0], expected_density_flux);
  }

  {
    SCOPED_TRACE("Momentum flux computation (x-direction)");
    const typename FluxType::value_type expected_momentum_x_flux{
      {VectorizedArrayType(2.7842227378190243e-06),
       VectorizedArrayType(-4.176334106728539e-06),
       VectorizedArrayType(-5.5684454756380519e-06)}};
    MeltPoolDG::TestUtils::expect_double_eq(flux[1], expected_momentum_x_flux);
  }

  {
    SCOPED_TRACE("Momentum flux computation (y-direction)");
    const typename FluxType::value_type expected_momentum_y_flux{
      {VectorizedArrayType(-4.176334106728539e-06),
       VectorizedArrayType(8.4703294725430034e-22),
       VectorizedArrayType(-6.9605568445475641e-06)}};
    // As we expect to substract two values resulting in almost zero and therefore absorption can be
    // observed here, we use a near comparison with a tight tolerance instead of an expect double
    // comparison.
    MeltPoolDG::TestUtils::expect_near(flux[2],
                                       expected_momentum_y_flux,
                                       VectorizedArrayType::size(),
                                       1e-18);
  }

  {
    SCOPED_TRACE("Momentum flux computation (z-direction)");
    const typename FluxType::value_type expected_momentum_z_flux{
      {VectorizedArrayType(-5.5684454756380519e-06),
       VectorizedArrayType(-6.9605568445475641e-06),
       VectorizedArrayType(-2.7842227378190268e-06)}};
    MeltPoolDG::TestUtils::expect_double_eq(flux[3], expected_momentum_z_flux);
  }

  {
    SCOPED_TRACE("Energy flux computation");
    const typename FluxType::value_type expected_energy_flux{
      {VectorizedArrayType(-0.042784766064157681),
       VectorizedArrayType(-0.085616474496499437),
       VectorizedArrayType(-0.12844818292884119)}};
    MeltPoolDG::TestUtils::expect_double_eq(flux[dim + 1], expected_energy_flux);
  }
}

/**
 * Laplace equilibrium of the HLLP0 interface Riemann solver: for two phases at rest with the
 * pressure jump p_gas - p_liquid = delta_p, which is prescribed by surface tension, the contact
 * velocity vanishes and the intermediate pressures equal the pressures of the phases.
 */
TEST(CompressibleFlowKernelsTest, HLLP0LaplaceEquilibrium)
{
  constexpr int dim_2d      = 2;
  using VectorizedArrayType = dealii::VectorizedArray<double>;
  using ValueType           = MeltPoolDG::CompressibleFlow::ConservedVariablesType<dim_2d, double>;
  using GradientType = MeltPoolDG::CompressibleFlow::ConservedVariablesGradientType<dim_2d, double>;
  using StateViewType = MeltPoolDG::CompressibleFlow::DofStateView<dim_2d, double, const ValueType>;
  using ConvectiveKernelType =
    MeltPoolDG::CompressibleFlow::ConvectiveFlux<dim_2d, double, ValueType, GradientType>;

  constexpr double reference_pressure = 1.e5;
  constexpr double sound_speed        = 10.;
  constexpr double delta_p            = 98.; // sigma / r for sigma = 24.5 and r = 0.25

  const auto create_material = [&](const double reference_density) {
    MeltPoolDG::CompressibleFlow::MaterialPhaseData<double> material;
    material.eos_type = MeltPoolDG::CompressibleFlow::EquationOfState::weakly_compressible;
    material.specific_isochoric_heat                                  = 1.;
    material.reference_density                                        = reference_density;
    material.eos_data.weakly_compressible.reference_state_pressure    = reference_pressure;
    material.eos_data.weakly_compressible.reference_state_density     = reference_density;
    material.eos_data.weakly_compressible.reference_state_sound_speed = sound_speed;
    return material;
  };
  const auto material_liquid = create_material(1000.);
  const auto material_gas    = create_material(100.);

  // phases at rest: liquid at the reference pressure, gas at the reference pressure plus delta_p
  const auto create_state = [](const double density) {
    ValueType state;
    state[0]          = VectorizedArrayType(density);
    state[dim_2d + 1] = VectorizedArrayType(density * 1. /*c_v*/ * 1. /*temperature*/);
    return state;
  };
  const ValueType w_liquid = create_state(1000.);
  const ValueType w_gas    = create_state(100. + delta_p / (sound_speed * sound_speed));

  const StateViewType liquid_state(w_liquid, material_liquid);
  const StateViewType gas_state(w_gas, material_gas);

  // interface normal pointing out of the liquid phase
  dealii::Tensor<1, dim_2d, VectorizedArrayType> normal;
  normal[0] = 0.6;
  normal[1] = 0.8;

  const auto [flux_liquid, flux_gas, interface_velocity] =
    MeltPoolDG::Multiphase::calculate_convective_interface_flux_HLLP0<dim_2d,
                                                                      double,
                                                                      ValueType,
                                                                      GradientType,
                                                                      StateViewType>(
      liquid_state,
      gas_state,
      normal,
      ConvectiveKernelType(material_liquid),
      ConvectiveKernelType(material_gas),
      0. /*m_dot_evap*/,
      VectorizedArrayType(delta_p));

  {
    SCOPED_TRACE("Interface velocity");
    MeltPoolDG::TestUtils::expect_near(interface_velocity,
                                       VectorizedArrayType(0.),
                                       VectorizedArrayType::size(),
                                       1e-12);
  }

  // normal fluxes: no mass and energy flux, momentum flux p * n with the pressure of the
  // respective phase
  for (const bool is_gas : {false, true})
    {
      SCOPED_TRACE(is_gas ? "Normal flux gas phase" : "Normal flux liquid phase");
      const auto  &flux     = is_gas ? flux_gas : flux_liquid;
      const double pressure = reference_pressure + (is_gas ? delta_p : 0.);

      MeltPoolDG::TestUtils::expect_near(flux[0] * normal,
                                         VectorizedArrayType(0.),
                                         VectorizedArrayType::size(),
                                         1e-9);
      for (unsigned int d = 0; d < dim_2d; ++d)
        MeltPoolDG::TestUtils::expect_near(flux[1 + d] * normal,
                                           VectorizedArrayType(pressure * normal[d][0]),
                                           VectorizedArrayType::size(),
                                           1e-7);
      MeltPoolDG::TestUtils::expect_near(flux[dim_2d + 1] * normal,
                                         VectorizedArrayType(0.),
                                         VectorizedArrayType::size(),
                                         1e-9);
    }
}

/**
 * Tangential no-slip penalty of the viscous interface flux of "HLLP0 and penalty": compared with
 * the flux without the penalty (γ = 0), the momentum fluxes change by ±γ (p + 1)² μ_h / h times
 * the tangential velocity jump (harmonic mean μ_h of the viscosities), with no normal component,
 * and the energy fluxes by the work of this force with the mean velocity. A purely normal velocity
 * jump is not penalized.
 */
TEST(CompressibleFlowKernelsTest, HLLP0PenaltyTangentialNoSlip)
{
  constexpr int dim_2d      = 2;
  using VectorizedArrayType = dealii::VectorizedArray<double>;
  using ValueType           = MeltPoolDG::CompressibleFlow::ConservedVariablesType<dim_2d, double>;
  using GradientType = MeltPoolDG::CompressibleFlow::ConservedVariablesGradientType<dim_2d, double>;
  using FluxType     = MeltPoolDG::CompressibleFlow::FluxType<dim_2d, double>;
  using StateViewType =
    MeltPoolDG::CompressibleFlow::DofValueAndGradientStateView<dim_2d,
                                                               double,
                                                               const ValueType,
                                                               const GradientType>;
  using DiffusiveKernelType = MeltPoolDG::CompressibleFlow::
    DiffusiveFlux<dim_2d, double, ValueType, GradientType, FluxType>;

  const auto create_material = [](const double reference_density, const double viscosity) {
    MeltPoolDG::CompressibleFlow::MaterialPhaseData<double> material;
    material.eos_type = MeltPoolDG::CompressibleFlow::EquationOfState::weakly_compressible;
    material.specific_isochoric_heat                                  = 1.;
    material.reference_density                                        = reference_density;
    material.dynamic_viscosity                                        = viscosity;
    material.thermal_conductivity                                     = 0.;
    material.eos_data.weakly_compressible.reference_state_pressure    = 1.e5;
    material.eos_data.weakly_compressible.reference_state_density     = reference_density;
    material.eos_data.weakly_compressible.reference_state_sound_speed = 10.;
    return material;
  };
  const auto material_liquid = create_material(1000., 10.);
  const auto material_gas    = create_material(100., 1.);

  MeltPoolDG::CompressibleFlow::OperationData<double> flow_data;
  flow_data.fe.degree = 1;
  const MeltPoolDG::Multiphase::PhaseChangeData<double>        phase_change_data;
  const MeltPoolDG::CompressibleFlow::CutSolverData<double>    cut_data;
  const MeltPoolDG::Flow::DarcyDampingData<double>             darcy_damping_data;
  const MeltPoolDG::ScratchData<dim_2d, dim_2d, double>        scratch_data(MPI_COMM_SELF, 0, true);
  MeltPoolDG::Multiphase::CompressibleFlowPhaseCouplingData<double> coupling_without_penalty;
  coupling_without_penalty.hllp0_and_penalty.penalty_parameter_tangential_velocity_jump = 0.;
  auto coupling_with_penalty = coupling_without_penalty;
  constexpr double gamma     = 2.;
  coupling_with_penalty.hllp0_and_penalty.penalty_parameter_tangential_velocity_jump = gamma;

  const auto create_scratch_data = [&](const auto &coupling_data) {
    return MeltPoolDG::CompressibleFlow::MultiphaseOperationScratchData<dim_2d, double>(
      flow_data,
      material_gas,
      material_liquid,
      phase_change_data,
      cut_data,
      coupling_data,
      darcy_damping_data,
      scratch_data,
      0,
      0);
  };
  const auto scratch_without_penalty = create_scratch_data(coupling_without_penalty);
  const auto scratch_with_penalty    = create_scratch_data(coupling_with_penalty);

  // interface normal pointing out of the liquid phase and tangent
  dealii::Tensor<1, dim_2d, VectorizedArrayType> normal;
  normal[0] = 0.6;
  normal[1] = 0.8;
  dealii::Tensor<1, dim_2d, VectorizedArrayType> tangent;
  tangent[0] = -0.8;
  tangent[1] = 0.6;

  const auto create_state = [](const double                                          density,
                               const dealii::Tensor<1, dim_2d, VectorizedArrayType> &velocity) {
    ValueType state;
    state[0] = VectorizedArrayType(density);
    for (unsigned int d = 0; d < dim_2d; ++d)
      state[1 + d] = density * velocity[d];
    state[dim_2d + 1] = VectorizedArrayType(density) + 0.5 * density * (velocity * velocity);
    return state;
  };

  constexpr double cell_size = 0.05;
  const double     mu_h      = 2. * 10. * 1. / (10. + 1.);
  const double     slip_coefficient = gamma * 4. /*(p + 1)^2*/ * mu_h / cell_size;

  // velocities with a normal and a tangential jump; the second case has a normal jump only
  for (const double tangential_jump : {0.3, 0.})
    {
      SCOPED_TRACE("tangential jump " + std::to_string(tangential_jump));

      const dealii::Tensor<1, dim_2d, VectorizedArrayType> velocity_gas =
        VectorizedArrayType(0.1) * normal + VectorizedArrayType(-0.2) * tangent;
      const dealii::Tensor<1, dim_2d, VectorizedArrayType> velocity_liquid =
        VectorizedArrayType(0.15) * normal +
        VectorizedArrayType(-0.2 + tangential_jump) * tangent;

      const ValueType w_liquid = create_state(1000., velocity_liquid);
      const ValueType w_gas    = create_state(100., velocity_gas);
      GradientType    grad_liquid, grad_gas;
      for (unsigned int c = 0; c < dim_2d + 2; ++c)
        for (unsigned int d = 0; d < dim_2d; ++d)
          {
            grad_liquid[c][d] = VectorizedArrayType(0.1 * (c + 1) * (d + 2));
            grad_gas[c][d]    = VectorizedArrayType(-0.05 * (c + 2) * (d + 1));
          }

      const StateViewType liquid_state(w_liquid, grad_liquid, material_liquid);
      const StateViewType gas_state(w_gas, grad_gas, material_gas);

      const auto compute = [&](const auto &multiphase_scratch_data) {
        return MeltPoolDG::Multiphase::
          calculate_viscous_interface_flux_method_3<dim_2d, double, ValueType, GradientType>(
            liquid_state,
            gas_state,
            normal,
            10. / 11.,
            1. / 11.,
            DiffusiveKernelType(material_liquid),
            DiffusiveKernelType(material_gas),
            multiphase_scratch_data,
            cell_size,
            0. /*m_dot_evap*/,
            0. /*delta_T*/,
            0. /*laser_heat_source*/);
      };
      const auto [liquid_without, gas_without] = compute(scratch_without_penalty);
      const auto [liquid_with, gas_with]       = compute(scratch_with_penalty);

      const dealii::Tensor<1, dim_2d, VectorizedArrayType> mean_velocity =
        0.5 * (velocity_liquid + velocity_gas);
      for (unsigned int d = 0; d < dim_2d; ++d)
        {
          const VectorizedArrayType expected = slip_coefficient * tangential_jump * tangent[d];
          MeltPoolDG::TestUtils::expect_near(liquid_with[1 + d] - liquid_without[1 + d],
                                             expected,
                                             VectorizedArrayType::size(),
                                             1e-10);
          MeltPoolDG::TestUtils::expect_near(gas_with[1 + d] - gas_without[1 + d],
                                             -expected,
                                             VectorizedArrayType::size(),
                                             1e-10);
        }
      const VectorizedArrayType expected_energy =
        slip_coefficient * tangential_jump * (tangent * mean_velocity);
      MeltPoolDG::TestUtils::expect_near(liquid_with[dim_2d + 1] - liquid_without[dim_2d + 1],
                                         expected_energy,
                                         VectorizedArrayType::size(),
                                         1e-10);
      MeltPoolDG::TestUtils::expect_near(gas_with[dim_2d + 1] - gas_without[dim_2d + 1],
                                         -expected_energy,
                                         VectorizedArrayType::size(),
                                         1e-10);
      MeltPoolDG::TestUtils::expect_near(liquid_with[0] - liquid_without[0],
                                         VectorizedArrayType(0.),
                                         VectorizedArrayType::size(),
                                         1e-14);
    }
}

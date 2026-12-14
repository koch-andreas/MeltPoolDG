#pragma once

#include <deal.II/base/parameter_handler.h>

#include <meltpooldg/utilities/better_enum.hpp>
#include <meltpooldg/utilities/numbers.hpp>

#include <string>
#include <vector>

namespace MeltPoolDG::Multiphase
{
  BETTER_ENUM(InterfaceNumericalMethod, char, HLLP0_and_SIPG, HLLP0_and_penalty, penalty)

  // TODO: use EvaporationData for evaporation-specific parameters
  BETTER_ENUM(EvaporationModelType, char, constant, Knight)

  /// Spatial profile of the laser heat source at the interface
  BETTER_ENUM(LaserHeatSourceProfile, char, uniform, Gauss)

  /**
   * @brief Data structure, which contains parameters specifically for the phase coupling of
   * compressible multiphase simulations.
   */
  template <typename number>
  struct CompressibleFlowPhaseCouplingData
  {
    /// Evaporation mass flux (relevant for EvaporationModelType = "constant") (SI: kg/(m^2 s))
    number m_dot_evap = 0.;

    /// Evaporation model (Currently available: "constant" or "Knight")
    EvaporationModelType evaporation_model = EvaporationModelType::constant;

    /// Parameters for the laser heat source
    struct LaserHeatSource
    {
      /// Apply initial ramp function for laser heat source?
      bool do_ramp = false;

      /// Time for initial ramp of laser heat source (SI: s)
      number ramp_time = 0.;

      /// Laser power density (SI: W/m^2): the uniform absorbed heat flux (profile "uniform") or
      /// the absorbed peak intensity q0 on the beam axis (profile "Gauss")
      number laser_power_density = 0.;

      /**
       * Spatial profile: "uniform": q = q0 everywhere on the interface; "Gauss": absorbed heat
       * flux q = q0 exp(-2 s^2 / r^2) max(0, -n·d) with the distance s of the interface point to
       * the beam axis (through @p position along @p direction d), the beam radius r and the normal
       * n pointing out of the liquid. For a 3D beam of power P and absorptivity A,
       * q0 = 2 A P / (pi r^2).
       */
      LaserHeatSourceProfile profile = LaserHeatSourceProfile::uniform;

      /// Beam radius r (1/e^2 radius of the intensity) for the profile "Gauss" (SI: m)
      number radius = 0.;

      /// A point on the beam axis for the profile "Gauss" (the first dim entries are used)
      std::vector<number> position = {0., 0., 0.};

      /// Beam direction d for the profile "Gauss" (pointing towards the liquid; the first dim
      /// entries are used and normalized)
      std::vector<number> direction = {0., -1., 0.};
    } laser_heat_source;

    /// Numerical method for interface jump enforcement
    InterfaceNumericalMethod type = InterfaceNumericalMethod::HLLP0_and_penalty;

    /**
     * Weights of the viscous interface fluxes (HLLP0_and_SIPG, HLLP0_and_penalty). false: the
     * weights follow the diffusivities 2 μ + k / c_v of the phases; the jump of the viscous
     * fluxes (laser heat source, latent heat, ...) is split between the phases with these weights.
     * true: one-sided weights; the averaged viscous flux is the one of the gas and the liquid
     * receives the complete jump. With a large contrast of the heat capacities (metal and vapor),
     * the default puts a small fraction of the laser heat source into the gas, which it cannot
     * conduct away.
     */
    bool one_sided_interface_flux_weights = false;

    /// Constant surface tension coefficient (SI: N/m). The resulting pressure jump at the interface
    /// is $p_{gas} - p_{liquid} = -\sigma \kappa$ with the curvature $\kappa$, which is positive
    /// for a convex liquid phase.
    number surface_tension_coefficient = 0.;

    /**
     * Positivity limiter for the gas phase (ideal gas only), applied after each Runge-Kutta stage:
     * in a cell with a gas node whose pressure is below this floor (SI: Pa) or whose density is
     * not positive, all gas nodal values are replaced by their mean (the cell average for linear
     * elements); if the mean violates the floors as well, the density and the pressure are raised
     * to the floors. 0 (default): no limiter.
     */
    number gas_positivity_limiter_pressure_floor = 0.;

    /// Density floor (SI: kg/m^3) of the gas positivity limiter.
    number gas_positivity_limiter_density_floor = 1e-4;

    /**
     * Tangential part of the interface velocity passed to the level-set advection (the normal
     * part is the interface velocity of the Riemann solver): "mean" (default) of the velocities of
     * both phases, or "liquid" velocity only. With a fast gas flow along the interface (e.g. the
     * vapor flowing into an evaporation plume), the large tangential gas velocity together with
     * small differences between the normals of the level set and of the cut geometry gives a
     * spurious normal motion of the level set; "liquid" avoids it.
     */
    std::string level_set_tangential_velocity = "mean";

    /// Parameters specifically for the penalty interface numerical method
    struct Penalty
    {
      struct Coefficients
      {
        /// Density constraint penalty factor
        number density = std::numeric_limits<number>::max();

        /// Temperature constraint penalty factor
        number temperature = std::numeric_limits<number>::max();
      } coefficients;

      struct TargetValues
      {
        /// Target values for density for gas phase
        // TODO: remove from input file, only temporary required for testing
        number density_gas_phase = 0.;

        /// Target values for temperature for gas phase
        // TODO: remove from input file, only temporary required for testing
        number temperature_gas_phase = 0.;
      } target_values;

    } penalty;

    /// Parameters specifically for the HLLP0 and SIPG interface numerical method
    struct HLLP0_SIPG
    {
      /// Symmetric interior penalty parameter for the viscous interface term
      number interior_penalty_parameter_interface = 1.;

      /// Temperature jump (T_liquid - T_gas)
      number delta_T = 0.;
    } hllp0_and_sipg;

    /// Parameters specifically for the HLLP0 and penalty interface numerical method
    struct HLLP0_penalty
    {
      /// Penalty parameter for temperature jump constraint
      number penalty_parameter_temperature_jump = 1.;

      /**
       * Mean of the thermal conductivities in the coefficient of the temperature-jump penalty
       * (penalty parameter × mean / h): false: arithmetic mean (k_l + k_g) / 2; true: harmonic
       * mean 2 k_l k_g / (k_l + k_g). For a large contrast of the conductivities, the arithmetic
       * mean acts like heat conduction with the larger conductivity on the heat capacity of the
       * other phase and restricts the explicit time step severely.
       */
      bool harmonic_mean_temperature_jump_penalty = false;

      /**
       * Penalty parameter γ of the tangential no-slip constraint (only for dim > 1). The penalty
       * coefficient is γ (p + 1)² μ_h / h with the harmonic mean μ_h = 2 μ_l μ_g / (μ_l + μ_g)
       * of the dynamic viscosities, so the constraint vanishes if one phase is inviscid. The
       * default 0 switches the constraint off.
       */
      number penalty_parameter_tangential_velocity_jump = 0.;

      /**
       * Choked evaporation (Knight's model at the Mach number 1, i.e. p_gas / p_sat <= 0.206):
       * use the vapor state of Knight's relations at the outer edge of the Knudsen layer (density
       * and temperature at Ma = 1, normal velocity relative to the interface m_dot / rho) as the
       * gas state at the interface, i.e. the flux of the gas phase is the physical flux of this
       * state (sonic inflow into the gas, all characteristics enter the gas phase) and the liquid
       * flux follows from the Riemann problem of the liquid against it. Otherwise (default
       * false) the gas state at the interface is free (HLLP0) and may expand beyond Ma = 1.
       */
      bool choked_interface_state = false;

      /// Temperature jump (T_liquid - T_gas)
      number delta_T = 0.;
    } hllp0_and_penalty;

    /**
     * @brief Add compressible flow phase coupling parameters in the parameter handler.
     *
     * @param prm The parameter handler to which the parameters are added.
     */
    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("compressible flow phase coupling");
      {
        prm.add_parameter(
          "evaporation mass flux",
          m_dot_evap,
          "Evaporation mass"
          " flux at the phase interface. This parameter is only relevant if a given "
          "mass flux is considered, i.e. no thermodynamical model (Hertz-Knudsen "
          "theory) is applied.",
          dealii::Patterns::Double());
        prm.add_parameter(
          "one-sided interface flux weights",
          one_sided_interface_flux_weights,
          "Use one-sided weights for the viscous interface fluxes: the averaged viscous flux is "
          "the one of the gas and the liquid receives the complete jump of the fluxes (laser heat "
          "source, latent heat, ...). Default: weights from the diffusivities of the phases.");
        prm.add_parameter(
          "gas positivity limiter pressure floor",
          gas_positivity_limiter_pressure_floor,
          "Positivity limiter for the gas phase (ideal gas), applied after each Runge-Kutta stage: "
          "a cell with a gas node whose pressure is below this floor (SI: Pa) or whose density is "
          "not positive is set to the mean of its gas nodal values. 0: no limiter.",
          dealii::Patterns::Double(0.));
        prm.add_parameter("gas positivity limiter density floor",
                          gas_positivity_limiter_density_floor,
                          "Density floor (SI: kg/m^3) of the gas positivity limiter.",
                          dealii::Patterns::Double(0.));
        prm.add_parameter(
          "level set tangential velocity",
          level_set_tangential_velocity,
          "Tangential part of the interface velocity for the level-set advection: \"mean\" of "
          "the velocities of both phases or \"liquid\" velocity only.",
          dealii::Patterns::Selection("mean|liquid"));
        prm.add_parameter("evaporation model",
                          evaporation_model,
                          "Model for the computation of the evaporation mass flux. "
                          "The options are \"constant\", \"knight\".",
                          dealii::Patterns::Selection("constant|Knight"));
        prm.enter_subsection("laser heat source");
        prm.add_parameter("do ramp",
                          laser_heat_source.do_ramp,
                          "Apply initial ramp for laser heat source?",
                          dealii::Patterns::Bool());
        prm.add_parameter("ramp time",
                          laser_heat_source.ramp_time,
                          "Time for initial ramp of laser heat source [s].",
                          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.add_parameter("laser power density",
                          laser_heat_source.laser_power_density,
                          "Laser power density [W/m²]: the uniform absorbed heat flux (profile "
                          "\"uniform\") or the absorbed peak intensity q0 on the beam axis "
                          "(profile \"Gauss\").",
                          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.add_parameter(
          "profile",
          laser_heat_source.profile,
          "Spatial profile of the laser heat source at the interface. \"uniform\": the laser "
          "power density everywhere on the interface; \"Gauss\": absorbed heat flux "
          "q = q0 exp(-2 s^2 / r^2) max(0, -n.d) with the distance s to the beam axis, the beam "
          "radius r, the beam direction d and the normal n out of the liquid (3D beam of power P "
          "and absorptivity A: q0 = 2 A P / (pi r^2)).");
        prm.add_parameter("radius",
                          laser_heat_source.radius,
                          "Beam radius r (1/e^2 radius of the intensity) for the profile "
                          "\"Gauss\" [m].",
                          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.add_parameter("position",
                          laser_heat_source.position,
                          "A point on the beam axis for the profile \"Gauss\" (the first dim "
                          "entries are used).");
        prm.add_parameter("direction",
                          laser_heat_source.direction,
                          "Beam direction (towards the liquid) for the profile \"Gauss\" (the "
                          "first dim entries are used and normalized).");
        prm.leave_subsection();
        prm.add_parameter(
          "surface tension coefficient",
          surface_tension_coefficient,
          "Constant surface tension coefficient (N/m). The resulting pressure jump at the interface "
          "is p_gas - p_liquid = -sigma * kappa with the interface curvature kappa, which is "
          "positive for a convex liquid phase. Currently only supported for the interface "
          "numerical methods \"HLLP0_and_SIPG\" and \"HLLP0_and_penalty\". The minimum value is "
          "0.",
          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.add_parameter("type",
                          type,
                          "Numerical method for enforcing interface jump conditions. "
                          "The options are \"penalty\", \"HLLP0_and_SIPG\", \"HLLP0_and_penalty\".",
                          dealii::Patterns::Selection("penalty|HLLP0_and_SIPG|HLLP0_and_penalty"));
        prm.enter_subsection("penalty");
        prm.enter_subsection("coefficients");
        prm.add_parameter(
          "density",
          penalty.coefficients.density,
          "Density constraint penalty factor for enforcing the density in the gas phase. "
          "The minimum value is 0.",
          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.add_parameter(
          "temperature",
          penalty.coefficients.temperature,
          "Temperature constraint penalty factor for enforcing the temperature in the "
          "gas phase. The minimum value is 0.",
          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.leave_subsection();
        // TODO: In the case that the Hertz-Knudsen theory is considered, no target values should be
        // set in the user input
        prm.enter_subsection("target values");
        prm.add_parameter("density gas phase",
                          penalty.target_values.density_gas_phase,
                          "Target density of gas phase.",
                          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.add_parameter("temperature gas phase",
                          penalty.target_values.temperature_gas_phase,
                          "Target temperature of gas phase.",
                          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.leave_subsection();
        prm.leave_subsection();
        prm.enter_subsection("HLLP0 and SIPG");
        prm.add_parameter(
          "interior penalty parameter interface",
          hllp0_and_sipg.interior_penalty_parameter_interface,
          "Symmetric interior penalty parameter for the interface term. A good first "
          "guess is O(1/cell_size). Increase the parameter in the case of instabilities at the "
          "interface. The minimum value is 0.",
          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.add_parameter("delta T",
                          hllp0_and_sipg.delta_T,
                          "Temperature jump at the interface.",
                          dealii::Patterns::Double());
        prm.leave_subsection();
        prm.enter_subsection("HLLP0 and penalty");
        prm.add_parameter("penalty parameter temperature jump",
                          hllp0_and_penalty.penalty_parameter_temperature_jump,
                          "Penalty parameter for the temperature jump constraint.",
                          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.add_parameter(
          "harmonic mean temperature jump penalty",
          hllp0_and_penalty.harmonic_mean_temperature_jump_penalty,
          "Use the harmonic instead of the arithmetic mean of the thermal conductivities in the "
          "coefficient of the temperature-jump penalty (recommended for a large contrast of the "
          "conductivities, e.g. metal and vapor). The harmonic mean is close to twice the smaller "
          "conductivity, so raise the penalty parameter accordingly (e.g. 4-8).");
        prm.add_parameter(
          "penalty parameter tangential velocity jump",
          hllp0_and_penalty.penalty_parameter_tangential_velocity_jump,
          "Penalty parameter of the tangential no-slip constraint at the interface (dim > 1), "
          "scaled with (p + 1)^2 times the harmonic mean of the dynamic viscosities divided by the "
          "cell size. 0 switches the constraint off.",
          dealii::Patterns::Double(0., std::numeric_limits<number>::max()));
        prm.add_parameter(
          "choked interface state",
          hllp0_and_penalty.choked_interface_state,
          "For choked evaporation (evaporation model Knight at the Mach number 1), use Knight's "
          "vapor state at the outer edge of the Knudsen layer (Ma = 1) as the gas state at the "
          "interface: the gas flux is the physical flux of this state, the liquid flux follows "
          "from the Riemann problem of the liquid against it. Prevents the discrete vapor at the "
          "interface from expanding beyond Ma = 1.");
        prm.add_parameter("delta T",
                          hllp0_and_penalty.delta_T,
                          "Temperature jump at the interface.",
                          dealii::Patterns::Double());
        prm.leave_subsection();
      }
      prm.leave_subsection();
    };

    /**
     * @brief Checks compressible flow phase coupling parameters after reading user input.
     */
    void
    post()
    {
      if (type == InterfaceNumericalMethod::penalty)
        {
          AssertThrow(penalty.coefficients.density != std::numeric_limits<number>::max(),
                      dealii::ExcMessage(
                        "You have to set the density constraint penalty factor for penalty "
                        "method."));
          AssertThrow(penalty.coefficients.temperature != std::numeric_limits<number>::max(),
                      dealii::ExcMessage(
                        "You have to set the temperature constraint penalty factor for penalty "
                        "method."));
        }

      if (surface_tension_coefficient > 0.)
        AssertThrow(type == InterfaceNumericalMethod::HLLP0_and_SIPG or
                      type == InterfaceNumericalMethod::HLLP0_and_penalty,
                    dealii::ExcMessage(
                      "Surface tension is currently only supported for the interface numerical "
                      "methods 'HLLP0_and_SIPG' and 'HLLP0_and_penalty'."));

      if (evaporation_model == EvaporationModelType::Knight)
        AssertThrow(type == InterfaceNumericalMethod::HLLP0_and_penalty,
                    dealii::ExcMessage(
                      "Knight's evaporation model is currently only supported for the "
                      "interface numerical method 'HLLP0_and_penalty'."));

      if (laser_heat_source.profile == LaserHeatSourceProfile::Gauss)
        {
          AssertThrow(laser_heat_source.radius > 0.,
                      dealii::ExcMessage(
                        "The Gaussian laser heat source requires a beam radius > 0."));
          AssertThrow(not laser_heat_source.position.empty() and
                        not laser_heat_source.direction.empty(),
                      dealii::ExcMessage("The Gaussian laser heat source requires the position "
                                         "and the direction of the beam axis."));
        }
    };
  };
} // namespace MeltPoolDG::Multiphase

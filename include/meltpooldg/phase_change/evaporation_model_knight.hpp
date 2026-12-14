#pragma once

#include <deal.II/base/vectorization.h>

#include <array>

namespace MeltPoolDG::Evaporation
{
  /**
   * @brief This class implements the evaporative mass flux and temperature jump for rapid evaporation according to
   * Knight's theory.
   *
   * Knight, C. J. (1979). Theoretical modeling of rapid surface vaporization with back pressure.
   * AIAA journal, 17(5), 519-523. DOI: 10.2514/3.61164
   *
   * It is derived from kinetic gas theory and couples the liquid and gaseous phase in a
   * thermodynamically consistent way.
   *
   * @tparam number Floating point type.
   * @tparam number_2 A vectorized array data type can be passed as second template parameter, that
   * is used for vectorized computation.
   *
   * @note By default, @p number_2 is set to the given floating point type @p number.
   *
   * @note Currently, a monoatomic ideal gas is assumed. In addition, the material is assumed to consist of one species
   * with averaged material properties. No component-wise evaporation behavior is considered for
   * alloys.
   */
  template <typename number, typename number_2 = number>
  class EvaporationModelKnight
  {
  public:
    /**
     * @brief Constructor.
     *
     * @param atmospheric_pressure Atmospheric pressure in the gas phase (gas chamber pressure).
     * @param boiling_temperature_at_atmospheric_pressure Boiling temperature of the considered material at atmospheric
     * pressure conditions.
     * @param latent_heat_of_evaporation Latent heat of evaporation.
     * @param specific_gas_constant Specific gas constant.
     * @param specific_heat_ratio_vapor Ratio of specific heats for the vapor phase.
     */
    explicit EvaporationModelKnight(const number atmospheric_pressure,
                                    const number boiling_temperature_at_atmospheric_pressure,
                                    const number latent_heat_of_evaporation,
                                    const number specific_gas_constant,
                                    const number specific_heat_ratio_vapor);

    /**
     * @brief Use Knight's theory to evaluate the current evaporative mass flux and temperature jump
     * T_liquid - T_gas.
     *
     * @param T_liquid Current liquid surface temperature.
     * @param Ma_gas Current Mach number in the gas phase at interface position.
     * @param n_active_lanes Number of active lanes in the VectorizedArray.
     *
     * @note This function just updates the current values for the evaporative mass flux and
     * temperature jump. Use the provided getter functions for access. Make sure to properly call
     * this function before you apply the getter functions for mass flux and temperature jump.
     */
    void
    reinit(const number_2    &T_liquid,
           const number_2    &Ma_gas,
           const unsigned int n_active_lanes = dealii::VectorizedArray<number>::size());

    /**
     * @brief Compute the Mach number of the vapor at the outer edge of the Knudsen layer from the
     * back pressure, i.e., close Knight's jump conditions with the ratio of the gas pressure to the
     * saturated vapor pressure at the liquid temperature.
     *
     * Knight's relations give p_gas / p_sat = f(Ma) (see compute_pressure_ratio()), which
     * decreases monotonically from f(0) = 1 to f(1) (≈ 0.206 for a monoatomic vapor). The inverse
     * is computed with an initial guess from a table and Newton iterations. The Mach number is
     * 0 for p_gas >= p_sat (no evaporation; condensation is not modeled) and 1 (choked flow) for
     * p_gas / p_sat <= f(1).
     *
     * @param T_liquid Current liquid surface temperature.
     * @param p_gas Current gas pressure at the interface.
     * @param n_active_lanes Number of active lanes in the VectorizedArray. Inactive lanes are set
     * to 0.
     *
     * @return Mach number of the vapor in [0, 1].
     */
    [[nodiscard]] number_2
    compute_mach_number(
      const number_2    &T_liquid,
      const number_2    &p_gas,
      const unsigned int n_active_lanes = dealii::VectorizedArray<number>::size()) const;

    /**
     * @brief Ratio p_gas / p_sat = (rho_gas / rho_sat) (T_gas / T_sat) at the outer edge of the
     * Knudsen layer for the given Mach number of the vapor according to Knight's theory.
     *
     * @param Ma_gas Mach number of the vapor (>= 0).
     *
     * @return Pressure ratio p_gas / p_sat.
     */
    [[nodiscard]] number
    compute_pressure_ratio(const number Ma_gas) const;

    /**
     * @brief Getter function for the evaporative mass flux.
     *
     * @return Evaporative mass flux.
     */
    [[nodiscard]] number_2
    get_evaporative_mass_flux() const
    {
      return evaporative_mass_flux;
    }

    /**
     * @brief Getter function for the temperature jump T_liquid - T_gas.
     *
     * @return Temperature jump T_liquid - T_gas.
     */
    [[nodiscard]] number_2
    get_temperature_jump() const
    {
      return temperature_jump;
    }

    /**
     * @brief Getter function for the Mach number of the vapor (the argument of the last call of
     * reinit()).
     */
    [[nodiscard]] number_2
    get_mach_number() const
    {
      return mach_number;
    }

    /**
     * @brief Getter function for the vapor density at the outer edge of the Knudsen layer
     * (Knight's relations, independent of the boiling threshold).
     */
    [[nodiscard]] number_2
    get_gas_density() const
    {
      return gas_density;
    }

    /**
     * @brief Getter function for the vapor temperature at the outer edge of the Knudsen layer
     * (Knight's relations, independent of the boiling threshold).
     */
    [[nodiscard]] number_2
    get_gas_temperature() const
    {
      return gas_temperature;
    }

  private:
    /// Atmospheric pressure in the gas phase (gas chamber pressure)
    const number atmospheric_pressure;

    /// Boiling temperature of the considered material at atmospheric pressure conditions
    const number boiling_temperature_at_atmospheric_pressure;

    /// Latent heat of evaporation
    const number latent_heat_of_evaporation;

    /// Specific gas constant
    const number specific_gas_constant;

    /// Ratio of specific heats for the vapor phase
    const number specific_heat_ratio_vapor;

    /// Temperature constant for Clausius-Clapeyron equation
    const number temperature_constant;

    /// Precomputed helper variable for the mass flux computation
    const number helper_mass_flux;

    /// Precomputed helper variable for the temperature ratio computation
    const number helper_temperature_ratio;

    /// Number of entries of the table of the pressure ratio
    static constexpr unsigned int n_table_entries = 101;

    /// Pressure ratio p_gas / p_sat at the Mach numbers i / (n_table_entries - 1)
    std::array<number, n_table_entries> pressure_ratio_table;

    /// Evaporative mass flux from Knight's theory
    number_2 evaporative_mass_flux{};

    /// Temperature jump from Knight's theory
    number_2 temperature_jump{};

    /// Mach number of the vapor of the last call of reinit()
    number_2 mach_number{};

    /// Vapor density at the outer edge of the Knudsen layer
    number_2 gas_density{};

    /// Vapor temperature at the outer edge of the Knudsen layer
    number_2 gas_temperature{};

    /**
     * @brief Calculate the temperature ratio T_gas/T_sat according to Knight's theory.
     *
     * @param m_g Dimensionless gas velocity.
     *
     * @return Temperature ratio T_gas/T_sat.
     */
    template <typename T>
    T
    compute_temperature_ratio(const T &m_g) const;

    /**
     * @brief Calculate the density ratio rho_gas/rho_sat according to Knight's theory.
     *
     * @param T_gas_over_T_sat Temperature ratio T_gas/T_sat.
     * @param m_g Dimensionless gas velocity.
     * @param exp_m_g_2 Precomputed exponential of the squared dimensionless gas velocity @p m_g.
     * @param erfc_m_g Precomputed complementary error function of the dimensionless gas velocity @p m_g.
     *
     * @return Density ratio rho_gas/rho_sat.
     */
    template <typename T>
    T
    compute_density_ratio(const T &T_gas_over_T_sat,
                          const T &m_g,
                          const T &exp_m_g_2,
                          const T &erfc_m_g) const;

    /**
     * @brief Calculate the factor beta according to Knight's theory.
     *
     * This factor corresponds to the amount of back-scattered atoms in the Knudsen layer.
     * It can be determined from kinetic gas theory.
     *
     * @param T_gas_over_T_sat Temperature ratio T_gas/T_sat.
     * @param rho_gas_over_rho_sat Density ratio rho_gas/rho_sat.
     * @param m_g Dimensionless velocity.
     * @param exp_m_g_2 Precomputed exponential of the squared dimensionless velocity @p m_g.
     *
     * @return Factor beta.
     */
    number_2
    compute_factor_beta(const number_2 &T_gas_over_T_sat,
                        const number_2 &rho_gas_over_rho_sat,
                        const number_2 &m_g,
                        const number_2 &exp_m_g_2) const;

    /**
     * @brief Restrict evaporation to liquid temperatures above the boiling temperature.
     *
     * This function simply sets the @p evaporative_mass_flux and @p temperature_jump to zero, if the
     * liquid surface temperature @p T_sat is below the boiling temperature.
     *
     * @param T_sat Saturated vapor temperature at liquid surface (=liquid surface temperature).
     */
    void
    apply_boiling_threshold(const number_2 &T_sat);
  };
} // namespace MeltPoolDG::Evaporation

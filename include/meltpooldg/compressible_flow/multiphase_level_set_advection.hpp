/**
 * @brief This file is only relevant temporarily and solves the level-set advection for one-dimensional
 * test cases. When the incorporation of a full level-set velocity field is considered, the
 * already available functionalities should be used.
 */

// TODO: remove/restructure, when level-set advection and reinitialization (and velocity field
// extrapolation) are incorporated

#pragma once

#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/utilities.h>

#include <deal.II/numerics/vector_tools_interpolate.h>

#include <meltpooldg/compressible_flow/interface_velocity_data.hpp>

#include <string>

namespace MeltPoolDG::Multiphase
{
  /**
   * @brief Class for the analytical advection of a 1D test case with two phase interfaces.
   *
   * @note The initial interface points are hard-coded for the case "oscillating_water_column".
   */
  template <int dim, typename number>
  class LevelSetOscillatingWaterColumn : public dealii::Function<dim, number>
  {
  public:
    /**
     * @brief Constructor.
     */
    explicit LevelSetOscillatingWaterColumn()
      : dealii::Function<dim, number>(1)
    {}

    /**
     * @brief Function to update the two interface coordinates for the case that two phase interfaces
     * exist.
     *
     * The phase interface coordinates are updated according to the current time step size and the
     * provided current interface velocity: dx = dt * v.
     *
     * @param time_step Current time step size.
     * @param interface_velocity Vector which contains the two current interface velocities.
     */
    void
    update_interface_positions(const number              &time_step,
                               const std::vector<number> &interface_velocity)
    {
      for (unsigned int i = 0; i < 2; ++i)
        interface_coordinates[i] += time_step * interface_velocity[i];
    }

    /**
     * @brief Analytical function for the level-set field for the "oscillating_water_column" case.
     *
     * @param p Point at which the function should be evaluated.
     */
    number
    value(const dealii::Point<dim, number> &p, const unsigned int /*component*/) const final
    {
      return std::min(p[0] - interface_coordinates[0], -(p[0] - interface_coordinates[1]));
    }

  private:
    /// Vector of interface coordinates
    // Note that the initial interface coordinates are aligned to the data in the case file
    // "oscillating_water_column.hpp".
    std::vector<number> interface_coordinates = {0.100156487, 0.800156487};
  };

  /**
   * @brief Class for the analytical advection of a 1D test case.
   *
   * @note This class exists only temporarily and should be removed.
   */
  template <int dim, typename number>
  class LevelSetAdvection
  {
  public:
    /**
     * @brief Function for analytical advection of a level-set field according to computed
     * interface velocities for one-dimensional simulations.
     *
     * @param level_set DoF vector for the current level-set field.
     * @param time_step Current time step size.
     * @param case_name Name of the considered simulation case.
     * @param scratch_data Scratch data object holding all relevant simulation data.
     * @param level_set_dof_idx DoF-index for the level-set field.
     * @param interface_velocity_data Interface velocities computed by the interface flux in the
     * last evaluation of the right-hand side of the flow operator.
     *
     * @note We consider two different strategies, depending on the simulation case. While for
     * single-interface simulations, the advection is straightforward, for two-interface
     * simulations, we use a separate function and interpolate a new level-set DoF vector at every
     * advection step.
     */
    void
    move_level_set(auto                                     &level_set,
                   const number                             &time_step,
                   const std::string                        &case_name,
                   const auto                               &scratch_data,
                   const int                                 level_set_dof_idx,
                   const InterfaceVelocityData<dim, number> &interface_velocity_data)
    {
      if (case_name == "oscillating_water_column")
        {
          // two phase boundaries
          level_set_oscillating_water_column.update_interface_positions(
            time_step, interface_velocity_data.normal_velocities);
          level_set.zero_out_ghost_values();
          dealii::VectorTools::interpolate(scratch_data->get_mapping(),
                                           scratch_data->get_dof_handler(level_set_dof_idx),
                                           level_set_oscillating_water_column,
                                           level_set);
          level_set.update_ghost_values();
        }
      else if (case_name == "two_phase" or case_name == "shell")
        {
          // one phase boundary

          // TODO: This is a current work-around, since the level-set advection is not yet fully
          // implemented. The mean value of the interface velocity is used to advect the level-set
          // field. In the future, a full level-set advection should be implemented, which uses the
          // full velocity field to advect the level-set field.
          const number velocity = interface_velocity_data.mean_normal_velocity(
            scratch_data->get_mpi_comm(level_set_dof_idx));

          for (unsigned int i = 0; i < level_set.locally_owned_size(); ++i)
            level_set.local_element(i) += time_step * velocity;

          level_set.update_ghost_values();
        }
      else if (case_name == "static_bubble")
        {
          // the interface is kept fixed (test of the equilibrium of the surface tension pressure
          // jump without interface motion)
        }
      else
        AssertThrow(false,
                    dealii::ExcMessage(
                      "Analytical function for level-set advection is "
                      "only supported for the cases 'oscillating_water_column', 'two_phase', "
                      "'shell', and 'static_bubble'."));
    }

  private:
    /// Object for the oscillating water column test case
    LevelSetOscillatingWaterColumn<dim, number> level_set_oscillating_water_column;
  };
} // namespace MeltPoolDG::Multiphase

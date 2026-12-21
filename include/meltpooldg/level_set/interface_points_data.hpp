#pragma once

#include <deal.II/base/parameter_handler.h>

#include <meltpooldg/core/finite_element_data.hpp>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Parameters of the Lagrangian interface points (see InterfacePoints).
   */
  struct InterfacePointsData
  {
    /// If true, the interface points are seeded on the zero level-set and advected.
    bool enable = false;

    /// Number of Gauss points per direction of the surface quadrature of the zero level-set in
    /// each cut cell, at which the interface points are seeded. The default value -1 is replaced
    /// by the degree of the level-set plus one in post().
    int n_points_1d = -1;

    /**
     * @brief Add the parameters to the ParameterHandler in the subsection "interface points".
     *
     * @param prm The ParameterHandler to which the parameters are added.
     */
    void
    add_parameters(dealii::ParameterHandler &prm);

    /**
     * @brief Set the default values, which depend on the finite element of the level-set.
     *
     * @param level_set_fe_data Finite element data of the level-set.
     */
    void
    post(const FiniteElementData &level_set_fe_data);

    /**
     * @brief Check the parameters.
     *
     * @throws If the number of points per direction is smaller than one.
     */
    void
    check_input_parameters() const;
  };
} // namespace MeltPoolDG::LevelSet

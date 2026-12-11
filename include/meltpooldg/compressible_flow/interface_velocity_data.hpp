#pragma once

#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/utilities.h>

#include <numeric>
#include <vector>

namespace MeltPoolDG::Multiphase
{
  /**
   * @brief Normal velocity of the phase interface at the quadrature points of the interface,
   * as computed by the interface flux (e.g. the HLLP0 Riemann solver), together with the
   * position, the normal vector and the integration weight of each quadrature point.
   *
   * The data is collected during the evaluation of the right-hand side of the compressible
   * multiphase operator and is used for the advection of the level-set field.
   *
   * @note The normal vector points out of the liquid phase (into the gas phase); the normal
   * velocity refers to this normal vector. The entries are stored in the order in which the
   * interface quadrature points are processed on the current process; only locally owned cells
   * contribute.
   */
  template <int dim, typename number>
  struct InterfaceVelocityData
  {
    /// Positions of the interface quadrature points.
    std::vector<dealii::Point<dim, number>> points;

    /// Unit normal vectors at the interface quadrature points (pointing out of the liquid).
    std::vector<dealii::Tensor<1, dim, number>> normals;

    /// Normal velocity of the interface at the quadrature points (with respect to @p normals).
    std::vector<number> normal_velocities;

    /// Integration weights (JxW) of the interface quadrature points.
    std::vector<number> weights;

    /// Velocity vector of the interface at the quadrature points: the normal component is the
    /// normal velocity, the tangential component is the one of the flow at the interface.
    std::vector<dealii::Tensor<1, dim, number>> velocities;

    /**
     * @brief Remove all entries.
     */
    void
    clear()
    {
      points.clear();
      normals.clear();
      normal_velocities.clear();
      weights.clear();
      velocities.clear();
    }

    /**
     * @brief Append the data of one interface quadrature point.
     *
     * @param velocity Velocity vector of the interface; its normal component should equal
     * @p normal_velocity.
     */
    void
    push_back(const dealii::Point<dim, number>     &point,
              const dealii::Tensor<1, dim, number> &normal,
              const number                          normal_velocity,
              const number                          weight,
              const dealii::Tensor<1, dim, number> &velocity)
    {
      points.push_back(point);
      normals.push_back(normal);
      normal_velocities.push_back(normal_velocity);
      weights.push_back(weight);
      velocities.push_back(velocity);
    }

    /**
     * @brief Append the data of one interface quadrature point without tangential velocity (the
     * velocity vector is @p normal_velocity times @p normal).
     */
    void
    push_back(const dealii::Point<dim, number>     &point,
              const dealii::Tensor<1, dim, number> &normal,
              const number                          normal_velocity,
              const number                          weight)
    {
      push_back(point, normal, normal_velocity, weight, normal_velocity * normal);
    }

    /**
     * @brief Number of locally stored interface quadrature points.
     */
    std::size_t
    size() const
    {
      return normal_velocities.size();
    }

    /**
     * @brief Arithmetic mean of the normal velocities over all interface quadrature points of
     * all processes.
     *
     * @param mpi_comm MPI communicator.
     *
     * @return Mean normal velocity (0, if there is no interface quadrature point).
     */
    number
    mean_normal_velocity(const MPI_Comm mpi_comm) const
    {
      const number local_sum =
        std::accumulate(normal_velocities.begin(), normal_velocities.end(), number(0.));
      const unsigned int local_size = normal_velocities.size();

      const number       global_sum  = dealii::Utilities::MPI::sum(local_sum, mpi_comm);
      const unsigned int global_size = dealii::Utilities::MPI::sum(local_size, mpi_comm);

      return global_size > 0 ? global_sum / global_size : number(0.);
    }
  };
} // namespace MeltPoolDG::Multiphase

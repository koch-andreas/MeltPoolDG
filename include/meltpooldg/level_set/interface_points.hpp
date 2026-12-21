#pragma once

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/particles/particle_handler.h>

#include <meltpooldg/utilities/conditional_ostream.hpp>

#include <utility>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Lagrangian points on the interface, which are advected with the flow.
   *
   * The points are seeded at the quadrature points of the zero isosurface \f$ \Gamma_h \f$ of a
   * level-set in the cut cells (seed()). In each time step, they are moved along the
   * characteristics
   * @f[
   *    \mathrm{d}\boldsymbol{x} / \mathrm{d}t = \boldsymbol{u}(\boldsymbol{x}, t)
   * @f]
   * from @f$t^n@f$ to @f$t^{n+1} = t^n + \Delta t@f$ by the explicit Euler method (advect()):
   * @f[
   *   \boldsymbol{x}^{n+1} = \boldsymbol{x}^n + \Delta t\,\boldsymbol{u}(\boldsymbol{x}^n, t^n).
   * @f]
   *
   * The points are stored in a dealii::Particles::ParticleHandler: a point is owned by the
   * process, which owns the cell containing it, and only the owner advects it. After the
   * advection, the points are handed over to the processes owning their new cells. Points, which
   * leave the domain, are removed. Each point has a globally unique id, which is assigned at the
   * seeding.
   *
   * @note The hand-over of the points only searches the cells around the closest vertex of the
   * old cell of a point and the ghost cells. Thus, the time-step size must be small enough such
   * that a point moves at most about one cell per time step. If a point is lost inside the domain,
   * advect() throws an exception.
   *
   * @tparam dim    Spatial dimension.
   * @tparam number Floating-point type.
   */
  template <int dim, typename number>
  class InterfacePoints
  {
  public:
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    /**
     * @brief Constructor.
     *
     * @param triangulation Triangulation, in whose cells the points are located.
     * @param mapping Mapping of the cells of @p triangulation.
     * @param pcout Output stream for the statistics.
     */
    InterfacePoints(const dealii::Triangulation<dim> &triangulation,
                    const dealii::Mapping<dim>       &mapping,
                    const ConditionalOStream         &pcout);

    /**
     * The signal connected to the particle handler captures this object, so it must not be
     * copied.
     */
    InterfacePoints(const InterfacePoints &) = delete;

    InterfacePoints &
    operator=(const InterfacePoints &) = delete;

    /**
     * @brief Seed the points at the quadrature points of the zero level-set of @p level_set in
     * the locally owned cut cells. All previous points are removed.
     *
     * @param dof_handler DoFHandler of the level set.
     * @param level_set Level set with up-to-date ghost values.
     * @param n_points_1d Number of Gauss points per direction of the surface quadrature.
     */
    void
    seed(const dealii::DoFHandler<dim> &dof_handler,
         const VectorType              &level_set,
         const unsigned int             n_points_1d);

    /**
     * @brief Move the points from @f$t^n@f$ to @f$t^{n+1} = t^n + \Delta t@f$ by the explicit Euler
     * method and hand them over to the processes owning their new cells.
     *
     * Points, which leave the domain, are removed. If a point is lost inside the domain, i.e. it
     * moved too far within one time step, an exception is thrown on all processes.
     *
     * @param velocity Advection velocity.
     * @param time Time @f$t^n@f$.
     * @param time_step Time-step size @f$\Delta t@f$.
     */
    void
    advect(dealii::Function<dim> &velocity, const number time, const number time_step);

    /**
     * @brief Number of points of all processes.
     */
    dealii::types::particle_index
    n_global_points() const;

    /**
     * @brief Particle handler, which stores the points owned by this process.
     */
    const dealii::Particles::ParticleHandler<dim> &
    get_particle_handler() const;

  private:
    /**
     * @brief Whether @p point is inside the domain, i.e. inside one of the coarse cells.
     */
    bool
    is_inside_domain(const dealii::Point<dim> &point) const;

    /// Output stream for the statistics.
    const ConditionalOStream pcout;

    /// Storage of the points owned by this process.
    dealii::Particles::ParticleHandler<dim> particle_handler;

    /// Id and location of the points lost by this process in the last call of advect().
    std::vector<std::pair<dealii::types::particle_index, dealii::Point<dim>>> lost_points;
  };
} // namespace MeltPoolDG::LevelSet

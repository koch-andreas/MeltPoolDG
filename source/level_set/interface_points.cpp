#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/grid/filtered_iterator.h>

#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/vector.h>

#include <deal.II/non_matching/quadrature_generator.h>

#include <meltpooldg/level_set/interface_points.hpp>
#include <meltpooldg/utilities/journal.hpp>

#include <string>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  using namespace dealii;

  template <int dim, typename number>
  InterfacePoints<dim, number>::InterfacePoints(const Triangulation<dim> &triangulation,
                                                const Mapping<dim>       &mapping,
                                                const ConditionalOStream &pcout)
    : pcout(pcout)
    , particle_handler(triangulation, mapping)
  {
    // Record the points, for which sort_particles_into_subdomains_and_cells() finds no cell, before
    // they are removed. This is called on the process, which owned the point before.
    particle_handler.signals.particle_lost.connect(
      [this](const Particles::ParticleIterator<dim> &particle,
             const typename Triangulation<dim>::active_cell_iterator & /*last cell*/) {
        lost_points.emplace_back(particle->get_id(), particle->get_location());
      });
  }

  template <int dim, typename number>
  void
  InterfacePoints<dim, number>::seed(const DoFHandler<dim> &dof_handler,
                                     const VectorType      &level_set,
                                     const unsigned int     n_points_1d)
  {
    particle_handler.clear_particles();

    // 1) quadrature points of the zero level-set in the locally owned cut cells
    struct SeedPoint
    {
      Point<dim>                                        location;
      Point<dim>                                        reference_location;
      typename Triangulation<dim>::active_cell_iterator cell;
    };

    std::vector<SeedPoint> seed_points;

    const hp::QCollection<1>                      quadrature_1d{QGauss<1>(n_points_1d)};
    NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(quadrature_1d,
                                                                       dof_handler,
                                                                       level_set);

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned())
          continue;

        quadrature_generator.generate(cell);

        // The quadrature points are given in reference space.
        for (const Point<dim> &unit_point :
             quadrature_generator.get_surface_quadrature().get_points())
          {
            seed_points.push_back(
              {particle_handler.get_mapping().transform_unit_to_real_cell(cell, unit_point),
               unit_point,
               cell});
          }
      }

    // 2) globally unique ids: the points of process p get the ids following the ones of the
    // processes 0, ..., p-1
    const auto [first_id /* first index on the local process*/,
                n_points /* total number of points */] =
      Utilities::MPI::partial_and_total_sum(static_cast<types::particle_index>(seed_points.size()),
                                            dof_handler.get_mpi_communicator());

    particle_handler.reserve(seed_points.size());
    for (unsigned int i = 0; i < seed_points.size(); ++i)
      particle_handler.insert_particle(seed_points[i].location,
                                       seed_points[i].reference_location,
                                       first_id + i,
                                       seed_points[i].cell);

    // insert_particle() does not update the number of particles
    particle_handler.update_cached_numbers();

    Journal::print_line(pcout,
                        "seeded " + std::to_string(n_points) + " interface points",
                        "interface_points");
  }

  template <int dim, typename number>
  void
  InterfacePoints<dim, number>::advect(Function<dim> &velocity,
                                       const number   time,
                                       const number   time_step)
  {
    velocity.set_time(time);

    // explicit Euler step of the locally owned points
    Vector<double> u(dim);
    for (auto particle = particle_handler.begin(); particle != particle_handler.end(); ++particle)
      {
        Point<dim> x = particle->get_location();
        velocity.vector_value(x, u);
        for (unsigned int d = 0; d < dim; ++d)
          x[d] += time_step * u[d];
        particle->set_location(x);
      }

    // hand over the points to the owners of their new cells; the points, for which no cell is
    // found, are recorded in lost_points and removed
    const types::particle_index n_points_old = particle_handler.n_global_particles();
    lost_points.clear();
    // sort the points into the processes and track lost points through the connected signal
    particle_handler.sort_particles_into_subdomains_and_cells();
    const types::particle_index n_points = particle_handler.n_global_particles();

    // A point is lost inside the domain, if it moved beyond the ghost layer of its process within
    // one time step. It is either signaled with a location inside the domain, or, if the
    // ParticleHandler associated it with an artificial cell, removed without signal.
    // (When a point jumps past the ghost layer, deal.II's fallback search can assign it to an
    // artificial cell.)
    types::particle_index n_lost_inside = 0;
    for (const auto &[id, location] : lost_points)
      if (is_inside_domain(location))
        ++n_lost_inside;

    const MPI_Comm              comm = particle_handler.get_triangulation().get_mpi_communicator();
    const types::particle_index n_lost =
      Utilities::MPI::sum(static_cast<types::particle_index>(lost_points.size()), comm);
    n_lost_inside = Utilities::MPI::sum(n_lost_inside, comm) + (n_points_old - n_points - n_lost);

    AssertThrow(n_lost_inside == 0,
                ExcMessage(std::to_string(n_lost_inside) +
                           " interface points were lost inside the domain. A point must not move "
                           "beyond the ghost layer of its process within one time step: reduce "
                           "the time-step size."));

    Journal::print_line(pcout,
                        "n interface points = " + std::to_string(n_points) + " (" +
                          std::to_string(n_lost) + " left the domain)",
                        "interface_points");
  }

  template <int dim, typename number>
  types::particle_index
  InterfacePoints<dim, number>::n_global_points() const
  {
    return particle_handler.n_global_particles();
  }

  template <int dim, typename number>
  const Particles::ParticleHandler<dim> &
  InterfacePoints<dim, number>::get_particle_handler() const
  {
    return particle_handler;
  }

  template <int dim, typename number>
  bool
  InterfacePoints<dim, number>::is_inside_domain(const Point<dim> &point) const
  {
    // The coarse cells are known on all processes.
    for (const auto &cell : particle_handler.get_triangulation().cell_iterators_on_level(0))
      if (cell->point_inside(point))
        return true;
    return false;
  }

  template class InterfacePoints<1, double>;
  template class InterfacePoints<2, double>;
  template class InterfacePoints<3, double>;
} // namespace MeltPoolDG::LevelSet

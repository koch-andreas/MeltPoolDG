#include <gtest/gtest.h>

#include <deal.II/base/function.h>
#include <deal.II/base/function_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/numerics/vector_tools.h>

#include <meltpooldg/level_set/interface_points.hpp>

#include <iostream>
#include <map>
#include <memory>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  namespace
  {
    using namespace dealii;

    /// Tests are done in 2d.
    constexpr int dim = 2;

    /// Number of Gauss points per direction of the surface quadrature for seeding the points.
    constexpr unsigned int n_points_1d = 3;

    /// Location of the vertical line @f$x = x_\Gamma@f$, which is not aligned with the grid.
    constexpr double x_line = 0.3;

    /// Number of cells per direction of the grid on [-1,1]^2.
    constexpr unsigned int n_cells_1d = 8;

    /**
     * Interface points seeded on the line @f$x = x_\Gamma@f$ on [-1,1]^2. The linear level set is
     * represented exactly by FE_Q(1), so the seeded points lie exactly on the line.
     */
    struct SeededPoints
    {
      Triangulation<dim>                            triangulation;
      FE_Q<dim>                                     fe;
      DoFHandler<dim>                               dof_handler;
      MappingQ<dim>                                 mapping;
      LinearAlgebra::distributed::Vector<double>    level_set;
      std::unique_ptr<InterfacePoints<dim, double>> points;

      /// Location of each point at the seeding, accessed by its id.
      std::map<types::particle_index, Point<dim>> seed_locations;

      SeededPoints()
        : fe(1)
        , mapping(1)
      {
        GridGenerator::hyper_cube(triangulation, -1., 1.);
        triangulation.refine_global(3);
        dof_handler.reinit(triangulation);
        dof_handler.distribute_dofs(fe);
        level_set.reinit(dof_handler.n_dofs());
        VectorTools::interpolate(mapping,
                                 dof_handler,
                                 ScalarFunctionFromFunctionObject<dim>(
                                   [](const Point<dim> &p) { return p[0] - x_line; }),
                                 level_set);

        points =
          std::make_unique<InterfacePoints<dim, double>>(triangulation,
                                                         mapping,
                                                         ConditionalOStream(std::cout, false));
        points->seed(dof_handler, level_set, n_points_1d);
        seed_locations = locations();
      }

      /// Current location of each point, accessed by its id.
      std::map<types::particle_index, Point<dim>>
      locations() const
      {
        std::map<types::particle_index, Point<dim>> result;
        for (const auto &particle : points->get_particle_handler())
          result[particle.get_id()] = particle.get_location();
        return result;
      }
    };

    /// Velocity @f$\boldsymbol{u} = (t, 0)@f$, which grows linearly in time.
    class LinearInTimeVelocity : public Function<dim>
    {
    public:
      LinearInTimeVelocity()
        : Function<dim>(dim)
      {}

      double
      value(const Point<dim> &, const unsigned int component) const override
      {
        return component == 0 ? this->get_time() : 0.;
      }
    };
  } // namespace

  /// The points lie on the line, each cut cell gets n_points_1d points and the ids are 0, ..., N-1.
  TEST(InterfacePointsTest, SeedOnLine)
  {
    const SeededPoints seeded;

    EXPECT_EQ(seeded.points->n_global_points(), n_cells_1d * n_points_1d);

    types::particle_index expected_id = 0;
    for (const auto &[id, location] : seeded.seed_locations)
      {
        EXPECT_EQ(id, expected_id++);
        EXPECT_NEAR(location[0], x_line, 1e-12);
      }
  }

  /**
   * For @f$\boldsymbol{u} = (t, 0)@f$, the explicit Euler method with the velocity at @f$t^n@f$
   * moves the points by @f$\Delta t^2 \sum_{n=0}^{N-1} n = \Delta t^2 N (N-1) / 2@f$. The points
   * cross the cell face at x = 0.5 and are associated with their new cells.
   */
  TEST(InterfacePointsTest, Advect)
  {
    SeededPoints seeded;

    LinearInTimeVelocity velocity;
    const double         time_step = 0.1;
    const unsigned int   n_steps   = 8;

    for (unsigned int n = 0; n < n_steps; ++n)
      seeded.points->advect(velocity, n * time_step, time_step);

    const auto locations = seeded.locations();
    ASSERT_EQ(locations.size(), seeded.seed_locations.size());

    // The exact displacement of the points in x-direction is computed by summing the time-dependent
    // velocity over the time steps.
    const double displacement = time_step * time_step * n_steps * (n_steps - 1) / 2.;
    for (const auto &[id, location] : locations)
      {
        const Point<dim> &seed_location = seeded.seed_locations.at(id);
        EXPECT_NEAR(location[0], seed_location[0] + displacement, 1e-12);
        EXPECT_NEAR(location[1], seed_location[1], 1e-12);
      }
  }

  /**
   * The points are moved upwards through the boundary y = 1: the points with y > 0.5 at the
   * seeding leave the domain and are removed without an exception.
   */
  TEST(InterfacePointsTest, LeaveDomain)
  {
    SeededPoints seeded;

    Functions::ConstantFunction<dim> velocity(std::vector<double>{0., 1.});
    const double                     time_step = 0.1;
    const unsigned int               n_steps   = 5;

    for (unsigned int n = 0; n < n_steps; ++n)
      seeded.points->advect(velocity, n * time_step, time_step);

    // the points in the two upper cells of the cut column
    const unsigned int n_left = 2 * n_points_1d;
    EXPECT_EQ(seeded.points->n_global_points(), seeded.seed_locations.size() - n_left);
  }
} // namespace MeltPoolDG::LevelSet

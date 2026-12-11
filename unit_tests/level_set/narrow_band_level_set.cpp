#include <gtest/gtest.h>

#include <deal.II/base/function.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/function_signed_distance.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/hp/fe_values.h>
#include <deal.II/hp/mapping_collection.h>
#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/vector.h>

#include <deal.II/non_matching/mesh_classifier.h>
#include <deal.II/non_matching/quadrature_generator.h>

#include <deal.II/numerics/vector_tools_interpolate.h>

#include <meltpooldg/core/scratch_data.hpp>
#include <meltpooldg/level_set/narrow_band_characteristic_map.hpp>
#include <meltpooldg/level_set/narrow_band_closest_point_tools.hpp>
#include <meltpooldg/level_set/narrow_band_continuous_reinitialization.hpp>
#include <meltpooldg/level_set/narrow_band_data.hpp>
#include <meltpooldg/level_set/narrow_band_interface_points.hpp>
#include <meltpooldg/level_set/narrow_band_level_set_operation.hpp>
#include <meltpooldg/level_set/narrow_band_semi_lagrangian_advection.hpp>
#include <meltpooldg/level_set/narrow_band_utilities.hpp>

#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  namespace
  {
    using number     = double;
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    /**
     * Polynomial level-set function of degree p, whose zero iso-surface intersects the domain
     * [-1,1]^dim: phi(x) = x_0^p + 0.4 x_1 - 0.3 x_0 x_1 + 0.1 (+ 0.2 x_2 in 3D).
     */
    template <int dim>
    class PolynomialLevelSet : public dealii::Function<dim>
    {
    public:
      explicit PolynomialLevelSet(const unsigned int degree)
        : degree(degree)
      {}

      double
      value(const dealii::Point<dim> &p, const unsigned int) const override
      {
        double value = std::pow(p[0], degree) + 0.4 * p[1] + 0.1;
        if (degree >= 2)
          value -= 0.3 * p[0] * p[1];
        if (dim == 3)
          value += 0.2 * p[dim - 1];
        return value;
      }

    private:
      const unsigned int degree;
    };

    /**
     * Narrow band of the zero level set of a polynomial level-set function on [-1,1]^dim: cut
     * cells and one layer of vertex neighbors.
     */
    template <int dim>
    struct NarrowBandFixture
    {
      dealii::parallel::distributed::Triangulation<dim> triangulation{MPI_COMM_WORLD};
      const unsigned int                                fe_degree;
      const dealii::hp::FECollection<dim>               fe_collection_band;
      const dealii::hp::FECollection<dim>               fe_collection_cut;
      dealii::DoFHandler<dim>                           dof_handler_band{triangulation};
      dealii::DoFHandler<dim>                           dof_handler_cut{triangulation};
      dealii::MappingQ<dim>                             mapping;
      const PolynomialLevelSet<dim>                     level_set_function;

      /**
       * Constructor. The cut cells are determined from the polynomial level set of degree
       * @p level_set_degree (default: @p fe_degree) or from @p function, if given.
       */
      explicit NarrowBandFixture(
        const unsigned int           fe_degree,
        const unsigned int           n_refinements,
        const unsigned int           level_set_degree = dealii::numbers::invalid_unsigned_int,
        const dealii::Function<dim> *function         = nullptr)
        : fe_degree(fe_degree)
        , fe_collection_band(NarrowBand::create_layered_band_fe_collection<dim>(fe_degree))
        , fe_collection_cut(NarrowBand::create_layered_cut_fe_collection<dim>(fe_degree))
        , mapping(fe_degree)
        , level_set_function(level_set_degree == dealii::numbers::invalid_unsigned_int ?
                               fe_degree :
                               level_set_degree)
      {
        dealii::GridGenerator::hyper_cube(triangulation, -1., 1.);
        triangulation.refine_global(n_refinements);

        // determine the cut cells from a DG level-set field on all cells
        dealii::DoFHandler<dim> dof_handler_full(triangulation);
        dof_handler_full.distribute_dofs(dealii::FE_DGQ<dim>(fe_degree));
        VectorType level_set_full(dof_handler_full.locally_owned_dofs(),
                                  dealii::DoFTools::extract_locally_relevant_dofs(dof_handler_full),
                                  MPI_COMM_WORLD);
        dealii::VectorTools::interpolate(mapping,
                                         dof_handler_full,
                                         function != nullptr ? *function : level_set_function,
                                         level_set_full);

        const std::vector<bool> is_cut_cell =
          NarrowBand::compute_cut_cells(dof_handler_full, level_set_full, fe_degree);

        NarrowBand::distribute_dofs_layered(
          is_cut_cell, 1, dof_handler_cut, fe_collection_cut, dof_handler_band, fe_collection_band);
      }

      void
      initialize_vector(const dealii::DoFHandler<dim> &dof_handler, VectorType &vector) const
      {
        vector.reinit(dof_handler.locally_owned_dofs(),
                      dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
                      MPI_COMM_WORLD);
      }
    };


    /**
     * Result of test_closed_interface().
     */
    template <int dim>
    struct ClosedInterfaceResult
    {
      typename NarrowBandContinuousReinitialization<dim, number>::CorrectionStatistics statistics;

      /// Minimum of s phi / h on the faces between the cut cells and the cells, which are not cut
      /// (s: sign of the neighbor cell), at 21^(dim-1) points per face.
      number min_value = std::numeric_limits<number>::max();

      /// Maximum jump of the level set across the faces between cut cells.
      number jump = 0.;

      /// Maximum change of the level set at the nodes of the cut cells.
      number max_change = 0.;

      /// Maximum change of the level set at the nodes on the upper faces of the cut cells.
      number max_change_top = 0.;

      /// Number of cells behind faces crossed by the interface before the correction (see
      /// NarrowBandContinuousReinitialization::find_cells_behind_open_faces()).
      unsigned int n_cells_behind_open_faces = 0;
    };

    /**
     * Closed-interface correction (NarrowBandContinuousReinitialization::close_interface()) of a
     * perturbed plane: the cut cells are the layer 0 < x_{d-1} < 0.25 of 8^dim cells on
     * [-1,1]^dim (zero level set x_{d-1} = 0.1), the cells below (above) the layer have the sign
     * -1 (+1). The level set phi = x_{d-1} - 0.1 - a prod_{e < d-1} sin(2 pi x_e) of the cut
     * cells leaves them through the faces to the cells above and below for a = 0.2 (open
     * interface).
     */
    template <int dim>
    ClosedInterfaceResult<dim>
    test_closed_interface(const unsigned int                                       fe_degree,
                          const number                                             amplitude,
                          const std::function<number(const dealii::Point<dim> &)> &function = {})
    {
      const dealii::ScalarFunctionFromFunctionObject<dim> plane(
        [](const dealii::Point<dim> &p) { return p[dim - 1] - 0.1; });
      const dealii::ScalarFunctionFromFunctionObject<dim> perturbed_plane(
        [&](const dealii::Point<dim> &p) {
          number perturbation = amplitude;
          for (unsigned int e = 0; e + 1 < dim; ++e)
            perturbation *= std::sin(2. * dealii::numbers::PI * p[e]);
          return function ? function(p) : p[dim - 1] - 0.1 - perturbation;
        });

      NarrowBandFixture<dim> fixture(fe_degree, 3, fe_degree, &plane);
      const number           h = 0.25;

      std::vector<int> cell_signs(fixture.triangulation.n_active_cells(), 0);
      for (const auto &cell : fixture.triangulation.active_cell_iterators())
        if (not cell->is_artificial())
          cell_signs[cell->active_cell_index()] = plane.value(cell->center()) > 0. ? 1 : -1;

      VectorType level_set, level_set_initial;
      fixture.initialize_vector(fixture.dof_handler_cut, level_set);
      dealii::VectorTools::interpolate(fixture.mapping,
                                       fixture.dof_handler_cut,
                                       perturbed_plane,
                                       level_set);
      level_set_initial = level_set;

      const dealii::ConditionalOStream                  pcout(std::cout, false);
      NarrowBandContinuousReinitialization<dim, number> continuous_reinitialization(
        fixture.mapping, fixture.triangulation, fe_degree, fixture.fe_collection_cut, pcout);
      continuous_reinitialization.distribute_dofs(fixture.dof_handler_cut);
      continuous_reinitialization.interpolate_from_discontinuous(fixture.dof_handler_cut,
                                                                 level_set);

      ClosedInterfaceResult<dim> result;
      result.n_cells_behind_open_faces = dealii::Utilities::MPI::sum(
        static_cast<unsigned int>(
          continuous_reinitialization.find_cells_behind_open_faces(cell_signs).size()),
        MPI_COMM_WORLD);
      result.statistics = continuous_reinitialization.close_interface(cell_signs, 0.01);
      continuous_reinitialization.interpolate_to_discontinuous(fixture.dof_handler_cut, level_set);

      // change at the nodes on the upper faces (x_{d-1} = 1 in unit coordinates)
      {
        dealii::Vector<number> values, values_initial;
        for (const auto &cell : fixture.dof_handler_cut.active_cell_iterators())
          {
            if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
              continue;
            values.reinit(cell->get_fe().n_dofs_per_cell());
            values_initial.reinit(cell->get_fe().n_dofs_per_cell());
            cell->get_dof_values(level_set, values);
            cell->get_dof_values(level_set_initial, values_initial);
            for (unsigned int i = 0; i < values.size(); ++i)
              if (cell->get_fe().get_unit_support_points()[i][dim - 1] > 1. - 1e-12)
                result.max_change_top =
                  std::max<number>(result.max_change_top, std::abs(values[i] - values_initial[i]));
          }
        result.max_change_top = dealii::Utilities::MPI::max(result.max_change_top, MPI_COMM_WORLD);
      }

      for (unsigned int i = 0; i < level_set.locally_owned_size(); ++i)
        result.max_change = std::max<number>(result.max_change,
                                             std::abs(level_set.local_element(i) -
                                                      level_set_initial.local_element(i)));

      // s phi on the faces to the cells, which are not cut, and the jump across the faces between
      // cut cells (locally owned and ghost neighbors)
      level_set.update_ghost_values();
      const unsigned int     n_points_1d = 21;
      const unsigned int     n_points    = dealii::Utilities::pow(n_points_1d, dim - 1);
      dealii::Vector<number> values, values_neighbor;
      for (const auto &cell : fixture.dof_handler_cut.active_cell_iterators())
        {
          if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
            continue;

          const auto &fe = cell->get_fe();
          values.reinit(fe.n_dofs_per_cell());
          cell->get_dof_values(level_set, values);
          for (const unsigned int f : cell->face_indices())
            {
              if (cell->at_boundary(f))
                continue;

              const auto neighbor = cell->neighbor(f);
              const bool is_cut   = neighbor->get_fe().n_dofs_per_cell() > 0;
              if (is_cut)
                {
                  values_neighbor.reinit(neighbor->get_fe().n_dofs_per_cell());
                  neighbor->get_dof_values(level_set, values_neighbor);
                }

              for (unsigned int q = 0; q < n_points; ++q)
                {
                  // point on the face in unit coordinates of the cell
                  dealii::Point<dim> unit_point;
                  for (unsigned int d = 0, index = q; d < dim; ++d)
                    if (d == f / 2)
                      unit_point[d] = f % 2;
                    else
                      {
                        unit_point[d] =
                          static_cast<number>(index % n_points_1d) / (n_points_1d - 1);
                        index /= n_points_1d;
                      }

                  number value = 0.;
                  for (unsigned int i = 0; i < values.size(); ++i)
                    value += values[i] * fe.shape_value(i, unit_point);

                  if (is_cut)
                    {
                      const auto x = fixture.mapping.transform_unit_to_real_cell(cell, unit_point);
                      const auto unit_point_neighbor =
                        fixture.mapping.transform_real_to_unit_cell(neighbor, x);
                      number value_neighbor = 0.;
                      for (unsigned int i = 0; i < values_neighbor.size(); ++i)
                        value_neighbor +=
                          values_neighbor[i] * fe.shape_value(i, unit_point_neighbor);
                      result.jump = std::max<number>(result.jump, std::abs(value - value_neighbor));
                    }
                  else
                    result.min_value =
                      std::min<number>(result.min_value,
                                       cell_signs[neighbor->active_cell_index()] * value / h);
                }
            }
        }

      result.min_value  = dealii::Utilities::MPI::min(result.min_value, MPI_COMM_WORLD);
      result.jump       = dealii::Utilities::MPI::max(result.jump, MPI_COMM_WORLD);
      result.max_change = dealii::Utilities::MPI::max(result.max_change, MPI_COMM_WORLD);
      return result;
    }

    /**
     * Semi-Lagrangian advection with a vanishing velocity of a planar level set, which is
     * continuous across the faces between the cut cells (as the level set of the semi-Lagrangian
     * band in the continuous level set space). The foot points coincide with the nodes, also on
     * the faces between the cut cells. Returns the maximum difference between the advected and
     * the old values on the cut cells.
     */
    template <int dim>
    number
    compute_semi_lagrangian_zero_velocity_error(const unsigned int fe_degree)
    {
      dealii::Tensor<1, dim> normal;
      normal[0] = 0.8;
      normal[1] = 0.6;
      const dealii::ScalarFunctionFromFunctionObject<dim> planar(
        [&](const dealii::Point<dim> &p) { return normal * p - 0.1037; });

      NarrowBandFixture<dim> fixture(fe_degree, 3, 1, &planar);

      std::vector<bool> is_cut_cell(fixture.triangulation.n_active_cells(), false);
      for (const auto &cell : fixture.dof_handler_band.active_cell_iterators())
        if (cell->is_locally_owned())
          is_cut_cell[cell->active_cell_index()] =
            cell->active_fe_index() == NarrowBand::ActiveFEIndex::cut;

      const auto fe_collection_band = NarrowBand::create_layered_band_fe_collection<dim>(fe_degree);
      const auto fe_collection_cut  = NarrowBand::create_layered_cut_fe_collection<dim>(fe_degree);
      dealii::DoFHandler<dim> dof_handler_band(fixture.triangulation);
      dealii::DoFHandler<dim> dof_handler_cut(fixture.triangulation);
      NarrowBand::distribute_dofs_layered(
        is_cut_cell, 1, dof_handler_cut, fe_collection_cut, dof_handler_band, fe_collection_band);

      VectorType level_set_cut, level_set_band;
      fixture.initialize_vector(dof_handler_cut, level_set_cut);
      fixture.initialize_vector(dof_handler_band, level_set_band);
      dealii::VectorTools::interpolate(fixture.mapping, dof_handler_cut, planar, level_set_cut);

      std::vector<int> cell_signs(fixture.triangulation.n_active_cells(), 0);
      for (const auto &cell : fixture.triangulation.active_cell_iterators())
        if (not cell->is_artificial())
          cell_signs[cell->active_cell_index()] = planar.value(cell->center()) > 0. ? 1 : -1;

      dealii::Functions::ZeroFunction<dim>           velocity_function(dim);
      const dealii::ConditionalOStream               pcout(std::cout, false);
      NarrowBandSemiLagrangianAdvection<dim, number> advection(pcout);
      advection.advect(dof_handler_cut,
                       level_set_cut,
                       dof_handler_band,
                       level_set_band,
                       cell_signs,
                       velocity_function,
                       0.,
                       0.1);

      number                 error = 0.;
      dealii::Vector<number> values, values_band;
      for (const auto &cell : dof_handler_cut.active_cell_iterators())
        {
          if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
            continue;
          values.reinit(cell->get_fe().n_dofs_per_cell());
          values_band.reinit(values.size());
          cell->get_dof_values(level_set_cut, values);
          cell->as_dof_handler_iterator(dof_handler_band)
            ->get_dof_values(level_set_band, values_band);
          for (unsigned int i = 0; i < values.size(); ++i)
            error = std::max<number>(error, std::abs(values[i] - values_band[i]));
        }

      return dealii::Utilities::MPI::max(error, MPI_COMM_WORLD);
    }

    /**
     * Rigid rotation u = omega (-x_1, x_0) about the origin (dim components).
     */
    template <int dim>
    class RotationVelocity : public dealii::Function<dim>
    {
    public:
      explicit RotationVelocity(const number omega)
        : dealii::Function<dim>(dim)
        , omega(omega)
      {}

      number
      value(const dealii::Point<dim> &p, const unsigned int component) const override
      {
        if (component == 0)
          return -omega * p[1];
        if (component == 1)
          return omega * p[0];
        return 0.;
      }

    private:
      const number omega;
    };

    /**
     * Uniform contraction u = -a (x - c) towards a center c (dim components).
     */
    template <int dim>
    class ContractionVelocity : public dealii::Function<dim>
    {
    public:
      ContractionVelocity(const dealii::Point<dim> &center, const number rate)
        : dealii::Function<dim>(dim)
        , center(center)
        , rate(rate)
      {}

      number
      value(const dealii::Point<dim> &p, const unsigned int component) const override
      {
        return -rate * (p[component] - center[component]);
      }

    private:
      const dealii::Point<dim> center;
      const number             rate;
    };

    /**
     * Time-reversed single-vortex velocity on the unit square (2 components), u = cos(pi t / T)
     * (-2 sin^2(pi x) sin(pi y) cos(pi y), 2 sin(pi x) cos(pi x) sin^2(pi y)).
     */
    class SingleVortexVelocity : public dealii::Function<2>
    {
    public:
      explicit SingleVortexVelocity(const number period)
        : dealii::Function<2>(2)
        , period(period)
      {}

      number
      value(const dealii::Point<2> &p, const unsigned int component) const override
      {
        const number pi     = dealii::numbers::PI;
        const number factor = std::cos(pi * this->get_time() / period);
        if (component == 0)
          return -2. * factor * std::pow(std::sin(pi * p[0]), 2) * std::sin(pi * p[1]) *
                 std::cos(pi * p[1]);
        return 2. * factor * std::sin(pi * p[0]) * std::cos(pi * p[0]) *
               std::pow(std::sin(pi * p[1]), 2);
      }

    private:
      const number period;
    };

    /**
     * Errors of the foot points at t = 0 of the nodes (FE_DGQ(2) support points) of all cells of
     * the unit square (32^2 cells) at the time @p end_time in the single-vortex flow (T = 4),
     * computed with the characteristic map (composition of the backward characteristics of the
     * time steps of size @p time_step) and by the backward integration over all time steps (one
     * Runge-Kutta step per time step), with respect to the backward integration with 4000
     * Runge-Kutta steps.
     */
    struct CharacteristicMapResult
    {
      /// Maximum error of the foot points of the characteristic map.
      number error_map = 0.;

      /// Maximum error of the foot points of the backward integration.
      number error_integration = 0.;

      /// Maximum difference of the foot points of the vertices computed from different cells.
      number max_vertex_mismatch = 0.;

      /// Number of extrapolated nodes in the last time step.
      unsigned int n_nodes_extrapolated = 0;
    };

    CharacteristicMapResult
    compute_characteristic_map_errors(const number time_step, const number end_time)
    {
      constexpr int                                     dim = 2;
      dealii::parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
      dealii::GridGenerator::hyper_cube(triangulation, 0., 1.);
      triangulation.refine_global(5);

      // band: all cells
      const dealii::FE_DGQ<dim> fe(2);
      dealii::DoFHandler<dim>   dof_handler(triangulation);
      dof_handler.distribute_dofs(fe);

      SingleVortexVelocity velocity(4.);

      NarrowBandCharacteristicMap<dim, number> map(triangulation,
                                                   2,
                                                   dealii::ConditionalOStream(std::cout, false));
      map.reset(dof_handler);

      const unsigned int      n_steps = static_cast<unsigned int>(std::round(end_time / time_step));
      CharacteristicMapResult result;
      for (unsigned int n = 0; n < n_steps; ++n)
        result.n_nodes_extrapolated =
          map.advance(velocity, n * time_step, time_step).n_nodes_extrapolated;

      const auto backward = [&](const dealii::Point<dim> &x, const unsigned int n_substeps) {
        const number       h = -end_time / n_substeps;
        dealii::Point<dim> y = x;
        const auto         u = [&](const dealii::Point<dim> &p, const number t) {
          velocity.set_time(t);
          return dealii::Tensor<1, dim>({velocity.value(p, 0), velocity.value(p, 1)});
        };
        for (unsigned int s = 0; s < n_substeps; ++s)
          {
            const number t1 = end_time + s * h;
            const auto   k1 = u(y, t1);
            const auto   k2 = u(y + 0.5 * h * k1, t1 + 0.5 * h);
            const auto   k3 = u(y + 0.5 * h * k2, t1 + 0.5 * h);
            const auto   k4 = u(y + h * k3, t1 + h);
            y += (h / 6.) * (k1 + 2. * k2 + 2. * k3 + k4);
          }
        return y;
      };

      std::map<unsigned int, dealii::Point<dim>> vertex_foot_points;
      for (const auto &cell : dof_handler.active_cell_iterators())
        {
          if (not cell->is_locally_owned())
            continue;
          for (const auto &unit_point : fe.get_unit_support_points())
            {
              const dealii::Point<dim> x =
                NarrowBand::internal::AffineCellMap<dim>(cell).to_real(unit_point);
              const dealii::Point<dim> exact = backward(x, 4000);
              result.error_map =
                std::max(result.error_map, map.foot_point(cell, unit_point).distance(exact));
              result.error_integration =
                std::max(result.error_integration, backward(x, n_steps).distance(exact));
            }
          for (const unsigned int v : cell->vertex_indices())
            {
              dealii::Point<dim> unit_vertex;
              for (unsigned int d = 0; d < dim; ++d)
                unit_vertex[d] = (v >> d) & 1U;
              const dealii::Point<dim> foot = map.foot_point(cell, unit_vertex);
              const auto [entry, inserted] =
                vertex_foot_points.emplace(cell->vertex_index(v), foot);
              if (not inserted)
                result.max_vertex_mismatch =
                  std::max(result.max_vertex_mismatch, entry->second.distance(foot));
            }
        }
      result.error_map = dealii::Utilities::MPI::max(result.error_map, MPI_COMM_WORLD);
      result.error_integration =
        dealii::Utilities::MPI::max(result.error_integration, MPI_COMM_WORLD);
      result.max_vertex_mismatch =
        dealii::Utilities::MPI::max(result.max_vertex_mismatch, MPI_COMM_WORLD);
      return result;
    }

    /**
     * Points (with their normal vectors) gathered from all processes without duplicates (points
     * with the same coordinates, e.g., points, which are stored on several processes), sorted
     * lexicographically.
     */
    template <int dim>
    std::vector<std::pair<dealii::Point<dim>, dealii::Tensor<1, dim>>>
    unique_points(std::vector<std::pair<dealii::Point<dim>, dealii::Tensor<1, dim>>> points)
    {
      const auto less = [](const auto &a, const auto &b) {
        for (unsigned int d = 0; d < dim; ++d)
          if (a.first[d] != b.first[d])
            return a.first[d] < b.first[d];
        return false;
      };
      std::sort(points.begin(), points.end(), less);
      points.erase(std::unique(points.begin(),
                               points.end(),
                               [](const auto &a, const auto &b) { return a.first == b.first; }),
                   points.end());
      return points;
    }

    /**
     * Statistics of the interface points of a circle (radius 0.3, signed distance function, p = 1,
     * 16^2 cells, cut cells and one layer of vertex neighbors).
     */
    template <int dim>
    struct InterfacePointsResult
    {
      /// Maximum distance of the points of the surface quadratures of the cells from the seeded
      /// points.
      number error_points = 0.;

      /// Length of the discrete interface (sum of the weights of the surface quadratures).
      number length = 0.;

      /// Maximum distance of the points after a full rigid rotation about the center of the domain
      /// from the closest initial point, and maximum deviation of their normal vectors from the
      /// normal vector of this point.
      number error_rotation = 0.;

      /// Maximum deviation of the distances of the advected points to the center from 0.3 / 3
      /// after the contraction, and maximum number of points per cell.
      number       error_contraction     = 0.;
      unsigned int max_n_points_per_cell = 0;

      /// Number of points owned by the processes (sum) and number of different points after the
      /// rotation (every point is owned by exactly one process).
      unsigned int n_owned_points_rotated  = 0;
      unsigned int n_unique_points_rotated = 0;

      /// Statistics of the assignment: initial, after the rotation, for the level set of a larger
      /// circle (after insert_points()), after the contraction.
      typename NarrowBandInterfacePoints<dim, number>::Statistics initial, rotated, larger,
        contracted;
    };

    /**
     * Interface points of a circle: the points seeded on the zero level set lie in the cut cells,
     * and the surface quadratures of the cells reproduce the positions of the points, their
     * weights (equal shares of the measure of the zero level set in the cell) sum up to the length
     * of the discrete interface. A full rigid rotation (100 time steps) returns the points and
     * their normal vectors to their initial values. For the level set of a larger circle (radius
     * increased by 0.4 h), the points are not supported (|phi| > 0.2 h) and are removed, and no
     * points are inserted (no neighboring points to interpolate between). A uniform contraction of
     * the circle by a factor of three (located in the narrow band of the circle of radius 0.1)
     * compresses the point set: the points closer than the minimum spacing h / (3 n) to an older
     * point are removed.
     *
     * The points are compared as sets (gathered from all processes), i.e., independent of their
     * order and of the process storing them.
     */
    template <int dim>
    InterfacePointsResult<dim>
    test_interface_points_circle()
    {
      InterfacePointsResult<dim> result;

      const number       radius = 0.3;
      const number       h      = 2. / 16.;
      dealii::Point<dim> center;
      center[0] = 0.4;
      const dealii::Functions::SignedDistance::Sphere<dim> sphere(center, radius);

      NarrowBandFixture<dim> fixture(1, 4, 1, &sphere);
      VectorType             level_set, level_set_band;
      fixture.initialize_vector(fixture.dof_handler_cut, level_set);
      fixture.initialize_vector(fixture.dof_handler_band, level_set_band);
      dealii::VectorTools::interpolate(fixture.mapping, fixture.dof_handler_cut, sphere, level_set);
      dealii::VectorTools::interpolate(fixture.mapping,
                                       fixture.dof_handler_band,
                                       sphere,
                                       level_set_band);

      const auto locate = [&](NarrowBandInterfacePoints<dim, number> &interface_points,
                              const dealii::DoFHandler<dim>          &dof_handler_band,
                              const VectorType                       &level_set_band) {
        const std::vector<bool> is_cut_cell =
          NarrowBand::compute_cut_cells(dof_handler_band, level_set_band, 1);
        return interface_points.locate(dof_handler_band, level_set_band, 2, is_cut_cell);
      };

      // points and normal vectors of all processes
      const auto gather = [](const NarrowBandInterfacePoints<dim, number> &interface_points) {
        std::vector<std::pair<dealii::Point<dim>, dealii::Tensor<1, dim>>> local;
        for (unsigned int k = 0; k < interface_points.get_points().size(); ++k)
          local.emplace_back(interface_points.get_points()[k], interface_points.get_normals()[k]);
        std::vector<std::pair<dealii::Point<dim>, dealii::Tensor<1, dim>>> all;
        for (const auto &part : dealii::Utilities::MPI::all_gather(MPI_COMM_WORLD, local))
          all.insert(all.end(), part.begin(), part.end());
        return unique_points(all);
      };

      const dealii::ConditionalOStream       pcout(std::cout, false);
      NarrowBandInterfacePoints<dim, number> interface_points(pcout);
      interface_points.seed(fixture.dof_handler_cut, level_set, 2);
      result.initial = locate(interface_points, fixture.dof_handler_band, level_set_band);
      const auto points_initial = gather(interface_points);

      // positions and weights of the surface quadratures of the cells (Cartesian cells of size h:
      // x = x_0 + h xi, JxW = w h^{dim-1} for unit normal vectors)
      for (const auto &cell : fixture.triangulation.active_cell_iterators())
        {
          if (not cell->is_locally_owned())
            continue;

          const auto quadrature = interface_points.get_surface_quadrature(cell);
          for (unsigned int q = 0; q < quadrature.size(); ++q)
            {
              const dealii::Point<dim> point =
                cell->vertex(0) + h * dealii::Tensor<1, dim>(quadrature.point(q));
              result.length += quadrature.weight(q) * std::pow(h, dim - 1);

              number distance = std::numeric_limits<number>::max();
              for (const auto &[x, n] : points_initial)
                distance = std::min(distance, x.distance(point));
              result.error_points = std::max(result.error_points, distance);
            }
        }
      result.length       = dealii::Utilities::MPI::sum(result.length, MPI_COMM_WORLD);
      result.error_points = dealii::Utilities::MPI::max(result.error_points, MPI_COMM_WORLD);

      // full rigid rotation about the center of the domain
      {
        RotationVelocity<dim> velocity(2. * dealii::numbers::PI);
        const number          time_step = 0.01;
        for (unsigned int n = 0; n < 100; ++n)
          interface_points.advect(velocity, n * time_step, time_step);
      }
      result.rotated = locate(interface_points, fixture.dof_handler_band, level_set_band);
      result.n_owned_points_rotated =
        dealii::Utilities::MPI::sum(static_cast<unsigned int>(interface_points.get_points().size()),
                                    MPI_COMM_WORLD);
      result.n_unique_points_rotated = gather(interface_points).size();
      for (const auto &[x, n] : gather(interface_points))
        {
          unsigned int closest  = 0;
          number       distance = std::numeric_limits<number>::max();
          for (unsigned int j = 0; j < points_initial.size(); ++j)
            if (x.distance(points_initial[j].first) < distance)
              {
                distance = x.distance(points_initial[j].first);
                closest  = j;
              }
          result.error_rotation = std::max(
            {result.error_rotation, distance, (n - points_initial[closest].second).norm()});
        }

      // level set of a larger circle: removal of the points (no insertion)
      {
        const dealii::Functions::SignedDistance::Sphere<dim> sphere_larger(center,
                                                                           radius + 0.4 * h);
        NarrowBandFixture<dim> fixture_larger(1, 4, 1, &sphere_larger);
        VectorType             level_set_larger, level_set_larger_band;
        fixture_larger.initialize_vector(fixture_larger.dof_handler_cut, level_set_larger);
        fixture_larger.initialize_vector(fixture_larger.dof_handler_band, level_set_larger_band);
        dealii::VectorTools::interpolate(fixture_larger.mapping,
                                         fixture_larger.dof_handler_cut,
                                         sphere_larger,
                                         level_set_larger);
        dealii::VectorTools::interpolate(fixture_larger.mapping,
                                         fixture_larger.dof_handler_band,
                                         sphere_larger,
                                         level_set_larger_band);

        NarrowBandInterfacePoints<dim, number> interface_points_larger(pcout);
        interface_points_larger.seed(fixture.dof_handler_cut, level_set, 2);
        locate(interface_points_larger, fixture_larger.dof_handler_band, level_set_larger_band);
        result.larger = interface_points_larger.insert_points(fixture_larger.dof_handler_cut,
                                                              level_set_larger,
                                                              fixture_larger.dof_handler_band,
                                                              2);
      }

      // uniform contraction by a factor of three: x(t) = c + (x_0 - c) exp(-a t), a t = ln 3
      {
        ContractionVelocity<dim> velocity(center, std::log(3.));
        const number             time_step = 0.05;
        for (unsigned int n = 0; n < 20; ++n)
          interface_points.advect(velocity, n * time_step, time_step);
      }

      // narrow band of the contracted circle
      const dealii::Functions::SignedDistance::Sphere<dim> sphere_contracted(center, radius / 3.);
      NarrowBandFixture<dim> fixture_contracted(1, 4, 1, &sphere_contracted);
      VectorType             level_set_contracted;
      fixture_contracted.initialize_vector(fixture_contracted.dof_handler_band,
                                           level_set_contracted);
      dealii::VectorTools::interpolate(fixture_contracted.mapping,
                                       fixture_contracted.dof_handler_band,
                                       sphere_contracted,
                                       level_set_contracted);
      result.contracted =
        locate(interface_points, fixture_contracted.dof_handler_band, level_set_contracted);

      for (const auto &[x, n] : gather(interface_points))
        result.error_contraction =
          std::max(result.error_contraction, std::abs(x.distance(center) - radius / 3.));

      for (const auto &cell : fixture_contracted.triangulation.active_cell_iterators())
        if (cell->is_locally_owned())
          result.max_n_points_per_cell =
            std::max<unsigned int>(result.max_n_points_per_cell,
                                   interface_points.get_surface_quadrature(cell).size());
      result.max_n_points_per_cell =
        dealii::Utilities::MPI::max(result.max_n_points_per_cell, MPI_COMM_WORLD);

      return result;
    }

    /**
     * Rotating circle (radius 0.3, center (0.4, 0), rigid rotation by a quarter turn in 25 time
     * steps, semi-Lagrangian band, p = 1, 32^2 cells on [-1,1]^2, geometric redistancing with the
     * penalty at the advected interface points in every time step, or sub-cycling of the level-set
     * update with the characteristic map).
     * Returns the mean signed radial deviation int_Gamma_h (|x - c| - R) ds / |Gamma_h| of the
     * discrete interface from the exact circle at the end.
     */
    template <int dim>
    number
    compute_rotating_circle_radial_deviation(const number time_step            = 0.01,
                                             const number level_set_update_cfl = 0.)
    {
      const unsigned int fe_degree = 1;
      const number       radius    = 0.3;
      const number       omega     = 2. * dealii::numbers::PI;

      dealii::parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
      dealii::GridGenerator::hyper_cube(triangulation, -1., 1.);
      triangulation.refine_global(5);

      ScratchData<dim, dim, number> scratch_data(MPI_COMM_WORLD, 0, true);
      scratch_data.set_mapping(std::make_shared<dealii::MappingQ<dim>>(1));

      NarrowBandData<number> narrow_band_data;
      narrow_band_data.level_set_update_cfl = level_set_update_cfl;

      auto velocity = std::make_shared<RotationVelocity<dim>>(omega);

      NarrowBandLevelSetOperation<dim, number> operation(
        scratch_data, triangulation, narrow_band_data, fe_degree, velocity);

      dealii::Point<dim> center;
      center[0] = 0.4;
      const dealii::Functions::SignedDistance::Sphere<dim> sphere(center, radius);
      operation.set_initial_condition(sphere);

      const unsigned int n_time_steps = static_cast<unsigned int>(std::round(0.25 / time_step));
      for (unsigned int n = 0; n < n_time_steps; ++n)
        {
          velocity->set_time(n * time_step);
          operation.advance_time_step(n * time_step, time_step);
        }

      // exact center after the rotation
      const number       angle = omega * n_time_steps * time_step;
      dealii::Point<dim> center_end;
      center_end[0] = std::cos(angle) * center[0];
      center_end[1] = std::sin(angle) * center[0];

      const auto &dof_handler = operation.get_dof_handler_cut();
      const auto &level_set   = operation.get_level_set();
      level_set.update_ghost_values();
      // Note: the generator keeps a pointer to the quadrature collection
      const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(fe_degree + 2)};
      dealii::NonMatching::DiscreteQuadratureGenerator<dim> generator(q_collection,
                                                                      dof_handler,
                                                                      level_set);

      number deviation = 0., length = 0.;
      for (const auto &cell : dof_handler.active_cell_iterators())
        if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
          {
            generator.generate(cell);
            const auto  &quadrature = generator.get_surface_quadrature();
            const number h          = cell->vertex(1)[0] - cell->vertex(0)[0];
            for (unsigned int q = 0; q < quadrature.size(); ++q)
              {
                const dealii::Point<dim> point =
                  cell->vertex(0) + h * dealii::Tensor<1, dim>(quadrature.point(q));
                const number weight = quadrature.weight(q) * std::pow(h, dim - 1);
                deviation += weight * (point.distance(center_end) - radius);
                length += weight;
              }
          }

      return dealii::Utilities::MPI::sum(deviation, MPI_COMM_WORLD) /
             dealii::Utilities::MPI::sum(length, MPI_COMM_WORLD);
    }

    /**
     * Velocity u = V - U sign(x - V_x t) e_x (sign(0) = 1) with the uniform velocity V (default:
     * zero): both halves of the domain move rigidly towards the plane x = V_x t, which moves with
     * the uniform velocity (dim components).
     */
    template <int dim>
    class ConvergingVelocity : public dealii::Function<dim>
    {
    public:
      explicit ConvergingVelocity(const number                  velocity,
                                  const dealii::Tensor<1, dim> &uniform_velocity = {})
        : dealii::Function<dim>(dim)
        , velocity(velocity)
        , uniform_velocity(uniform_velocity)
      {}

      number
      value(const dealii::Point<dim> &p, const unsigned int component) const override
      {
        if (component != 0)
          return uniform_velocity[component];
        return uniform_velocity[0] +
               (p[0] >= uniform_velocity[0] * this->get_time() ? -velocity : velocity);
      }

    private:
      const number                 velocity;
      const dealii::Tensor<1, dim> uniform_velocity;
    };

    /**
     * Velocity u = -U sign(y) e_y (sign(0) = 1): both halves of the domain move rigidly towards
     * the axis y = 0 (dim components).
     */
    template <int dim>
    class SqueezingVelocity : public dealii::Function<dim>
    {
    public:
      explicit SqueezingVelocity(const number velocity)
        : dealii::Function<dim>(dim)
        , velocity(velocity)
      {}

      number
      value(const dealii::Point<dim> &p, const unsigned int component) const override
      {
        if (component != 1)
          return 0.;
        return p[1] >= 0. ? -velocity : velocity;
      }

    private:
      const number velocity;
    };

    /**
     * Break-up of two overlapping circles (radius r = 0.24, distance D = 0.46 of the centers on
     * the axis y = 0), which are squeezed towards the axis with u = -U sign(y) e_y (U = 0.25): the
     * neck pinches off at t = sqrt(r^2 - D^2/4) / U = 0.274, and the two parts are lenses with
     * the length 2 * 2 r (pi - 2 asin(U t / r)) of their boundaries. Returns the relative error of
     * the length of the zero level set at t = 0.6 (advected points, subcell distance, sub-cycling
     * with the characteristic map, 32^2 cells).
     */
    template <int dim>
    number
    compute_breakup_circles_length_error(const number merge_distance)
    {
      const unsigned int fe_degree = 2;
      const number       radius = 0.24, distance = 0.46, velocity = 0.25, time_step = 0.01;
      const unsigned int n_time_steps = 60;

      dealii::parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
      dealii::GridGenerator::hyper_cube(triangulation, -1., 1.);
      triangulation.refine_global(5);

      ScratchData<dim, dim, number> scratch_data(MPI_COMM_WORLD, 0, true);
      scratch_data.set_mapping(std::make_shared<dealii::MappingQ<dim>>(1));

      NarrowBandData<number> narrow_band_data;
      narrow_band_data.level_set_update_cfl           = 0.5;
      narrow_band_data.advected_points.merge_distance = merge_distance;

      auto velocity_function = std::make_shared<SqueezingVelocity<dim>>(velocity);

      NarrowBandLevelSetOperation<dim, number> operation(
        scratch_data, triangulation, narrow_band_data, fe_degree, velocity_function);

      // signed distance of the union of the two overlapping disks (outside and away from the neck)
      dealii::Point<dim> center_minus, center_plus;
      center_minus[0] = 0.013 - 0.5 * distance;
      center_plus[0]  = 0.013 + 0.5 * distance;
      const dealii::ScalarFunctionFromFunctionObject<dim> initial_condition(
        [&](const dealii::Point<dim> &p) {
          return radius - std::min(p.distance(center_minus), p.distance(center_plus));
        });
      operation.set_initial_condition(initial_condition);

      for (unsigned int n = 0; n < n_time_steps; ++n)
        {
          velocity_function->set_time(n * time_step);
          operation.advance_time_step(n * time_step, time_step);
        }

      const auto &dof_handler = operation.get_dof_handler_cut();
      const auto &level_set   = operation.get_level_set();
      level_set.update_ghost_values();
      // Note: the generator keeps a pointer to the quadrature collection
      const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(fe_degree + 2)};
      dealii::NonMatching::DiscreteQuadratureGenerator<dim> generator(q_collection,
                                                                      dof_handler,
                                                                      level_set);

      number length = 0.;
      for (const auto &cell : dof_handler.active_cell_iterators())
        if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
          {
            generator.generate(cell);
            const auto  &quadrature = generator.get_surface_quadrature();
            const number h          = cell->vertex(1)[0] - cell->vertex(0)[0];
            for (unsigned int q = 0; q < quadrature.size(); ++q)
              length += quadrature.weight(q) * std::pow(h, dim - 1);
          }
      length = dealii::Utilities::MPI::sum(length, MPI_COMM_WORLD);

      const number squeeze = velocity * n_time_steps * time_step;
      const number exact_length =
        4. * radius * (dealii::numbers::PI - 2. * std::asin(squeeze / radius));
      return (length - exact_length) / exact_length;
    }

    /**
     * Restart: rotating circle; the level set is advanced by @p n_steps_before time steps, the
     * state is saved (archive and triangulation files), and it is advanced by @p n_steps_after
     * further time steps. Then, the state is loaded into a new triangulation and a new operation
     * and advanced by @p n_steps_after time steps. Returns the maximum difference of the DoF
     * values of the level set on the cut cells and on the band between both runs (-1, if the cut
     * cells or the band differ).
     */
    template <int dim>
    number
    compute_restart_difference(const NarrowBandData<number> &narrow_band_data,
                               const number                  time_step,
                               const unsigned int            n_steps_before,
                               const unsigned int            n_steps_after,
                               const std::string            &basename)
    {
      const unsigned int fe_degree = 1;

      auto velocity = std::make_shared<RotationVelocity<dim>>(2. * dealii::numbers::PI);

      dealii::Point<dim> center;
      center[0] = 0.4;
      const dealii::Functions::SignedDistance::Sphere<dim> sphere(center, 0.3);

      const auto advance = [&](NarrowBandLevelSetOperation<dim, number> &operation,
                               const unsigned int                        first,
                               const unsigned int                        n_steps) {
        for (unsigned int n = first; n < first + n_steps; ++n)
          {
            velocity->set_time(n * time_step);
            operation.advance_time_step(n * time_step, time_step);
          }
      };

      // DoF values of the level set on the cut cells and on the band of the locally owned cells
      using CellValues =
        std::map<dealii::CellId, std::pair<std::vector<number>, std::vector<number>>>;
      const auto collect = [](const NarrowBandLevelSetOperation<dim, number> &operation) {
        CellValues             cell_values;
        dealii::Vector<number> values;
        const auto             get_values =
          [&](const auto &cell, const VectorType &vector, std::vector<number> &result) {
            values.reinit(cell->get_fe().n_dofs_per_cell());
            if (values.size() > 0)
              cell->get_dof_values(vector, values);
            result.assign(values.begin(), values.end());
          };
        for (const auto &cell : operation.get_dof_handler_cut().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              auto &[cut_values, band_values] = cell_values[cell->id()];
              get_values(cell, operation.get_level_set(), cut_values);
              get_values(cell->as_dof_handler_iterator(operation.get_dof_handler_band()),
                         operation.get_level_set_band(),
                         band_values);
            }
        return cell_values;
      };

      std::stringstream archive_stream;
      CellValues        values_continued, values_restarted;
      {
        dealii::parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
        dealii::GridGenerator::hyper_cube(triangulation, -1., 1.);
        triangulation.refine_global(5);

        ScratchData<dim, dim, number> scratch_data(MPI_COMM_WORLD, 0, true);
        scratch_data.set_mapping(std::make_shared<dealii::MappingQ<dim>>(1));
        NarrowBandLevelSetOperation<dim, number> operation(
          scratch_data, triangulation, narrow_band_data, fe_degree, velocity);

        operation.set_initial_condition(sphere);
        advance(operation, 0, n_steps_before);

        {
          boost::archive::binary_oarchive archive(archive_stream);
          archive << static_cast<const NarrowBandLevelSetOperation<dim, number> &>(operation);
        }
        operation.prepare_for_serialization();
        triangulation.save(basename);

        advance(operation, n_steps_before, n_steps_after);
        values_continued = collect(operation);
      }
      {
        dealii::parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
        dealii::GridGenerator::hyper_cube(triangulation, -1., 1.);
        triangulation.load(basename);

        ScratchData<dim, dim, number> scratch_data(MPI_COMM_WORLD, 0, true);
        scratch_data.set_mapping(std::make_shared<dealii::MappingQ<dim>>(1));
        NarrowBandLevelSetOperation<dim, number> operation(
          scratch_data, triangulation, narrow_band_data, fe_degree, velocity);

        {
          boost::archive::binary_iarchive archive(archive_stream);
          archive >> operation;
        }
        operation.deserialize();

        advance(operation, n_steps_before, n_steps_after);
        values_restarted = collect(operation);
      }

      MPI_Barrier(MPI_COMM_WORLD);
      if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        for (const std::string suffix : {"", ".info", "_fixed.data", "_variable.data"})
          std::filesystem::remove(basename + suffix);

      bool   same_cells     = values_continued.size() == values_restarted.size();
      number max_difference = 0.;
      for (const auto &[id, values] : values_continued)
        {
          const auto it = values_restarted.find(id);
          if (it == values_restarted.end() or it->second.first.size() != values.first.size() or
              it->second.second.size() != values.second.size())
            {
              same_cells = false;
              continue;
            }
          for (unsigned int i = 0; i < values.first.size(); ++i)
            max_difference =
              std::max(max_difference, std::abs(values.first[i] - it->second.first[i]));
          for (unsigned int i = 0; i < values.second.size(); ++i)
            max_difference =
              std::max(max_difference, std::abs(values.second[i] - it->second.second[i]));
        }

      if (dealii::Utilities::MPI::min(same_cells ? 1 : 0, MPI_COMM_WORLD) == 0)
        return -1.;
      return dealii::Utilities::MPI::max(max_difference, MPI_COMM_WORLD);
    }

    /**
     * Two circles of the radius r = 0.25 with the initial distance D_0 = 0.6 of their centers
     * (0 -+ D_0 / 2, 0.013) move towards each other with the velocity U = 0.25 (ConvergingVelocity)
     * and merge at t = 0.2 (geometric redistancing in every time step, p = 2, advected points with
     * the subcell distance, 32^2 cells, U dt = 0.04 h). Returns the relative
     * error of the length of the zero level set at t = 0.4 (exact: the boundary of the union of the
     * two disks with D = 0.4) for the merge distance @p merge_distance. With the uniform velocity
     * @p uniform_velocity, the whole configuration moves with it, and the exact length is the
     * same.
     */
    template <int dim>
    number
    compute_merging_circles_length_error(const number                  merge_distance,
                                         const dealii::Tensor<1, dim> &uniform_velocity = {})
    {
      const unsigned int fe_degree = 2;
      const number       radius = 0.25, distance = 0.6, velocity = 0.25, time_step = 0.01;
      const unsigned int n_time_steps = 40;

      dealii::parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
      dealii::GridGenerator::hyper_cube(triangulation, -1., 1.);
      triangulation.refine_global(5);

      ScratchData<dim, dim, number> scratch_data(MPI_COMM_WORLD, 0, true);
      scratch_data.set_mapping(std::make_shared<dealii::MappingQ<dim>>(1));

      NarrowBandData<number> narrow_band_data;
      narrow_band_data.advected_points.merge_distance = merge_distance;

      auto velocity_function =
        std::make_shared<ConvergingVelocity<dim>>(velocity, uniform_velocity);

      NarrowBandLevelSetOperation<dim, number> operation(
        scratch_data, triangulation, narrow_band_data, fe_degree, velocity_function);

      // signed distance of the two disjoint disks
      dealii::Point<dim> center_minus, center_plus;
      center_minus[0] = -0.5 * distance;
      center_plus[0]  = 0.5 * distance;
      center_minus[1] = center_plus[1] = 0.013;
      const dealii::ScalarFunctionFromFunctionObject<dim> initial_condition(
        [&](const dealii::Point<dim> &p) {
          return radius - std::min(p.distance(center_minus), p.distance(center_plus));
        });
      operation.set_initial_condition(initial_condition);

      for (unsigned int n = 0; n < n_time_steps; ++n)
        {
          velocity_function->set_time(n * time_step);
          operation.advance_time_step(n * time_step, time_step);
        }

      const auto &dof_handler = operation.get_dof_handler_cut();
      const auto &level_set   = operation.get_level_set();
      level_set.update_ghost_values();
      // Note: the generator keeps a pointer to the quadrature collection
      const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(fe_degree + 2)};
      dealii::NonMatching::DiscreteQuadratureGenerator<dim> generator(q_collection,
                                                                      dof_handler,
                                                                      level_set);

      number length = 0.;
      for (const auto &cell : dof_handler.active_cell_iterators())
        if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
          {
            generator.generate(cell);
            const auto  &quadrature = generator.get_surface_quadrature();
            const number h          = cell->vertex(1)[0] - cell->vertex(0)[0];
            for (unsigned int q = 0; q < quadrature.size(); ++q)
              length += quadrature.weight(q) * std::pow(h, dim - 1);
          }
      length = dealii::Utilities::MPI::sum(length, MPI_COMM_WORLD);

      const number D = distance - 2. * velocity * n_time_steps * time_step;
      const number exact_length =
        4. * dealii::numbers::PI * radius - 4. * radius * std::acos(0.5 * D / radius);
      return (length - exact_length) / exact_length;
    }

    /**
     * Semi-Lagrangian advection of a planar signed distance function phi = n.x - c (|n| = 1) with
     * a constant velocity u: the back-traced level set phi(x - u dt) is reproduced exactly on all
     * candidate cells (cut cells and their vertex neighbors), since the polynomials of the cut
     * cells are exact and the distance to the planar interface with the sign of the cell is exact
     * for the foot points outside of the cut cells. If the signs of all cells are flipped, the
     * values with foot points outside of the cut cells change their sign, while the values with
     * foot points in the cut cells remain unchanged. The values are checked on the candidate cells
     * in the interior of the domain (the closest points of the nodes near the domain boundary may
     * be located outside of the cut cells). Returns the numbers of nodes with unchanged and with
     * flipped values for the flipped signs (summed over all processes).
     */
    template <int dim>
    std::pair<unsigned int, unsigned int>
    test_semi_lagrangian_planar(const unsigned int fe_degree)
    {
      dealii::Tensor<1, dim> normal;
      normal[0] = 0.8;
      normal[1] = 0.6;
      const dealii::ScalarFunctionFromFunctionObject<dim> planar(
        [&](const dealii::Point<dim> &p) { return normal * p - 0.1037; });

      NarrowBandFixture<dim> fixture(fe_degree, 3, 1, &planar);

      std::vector<bool> is_cut_cell(fixture.triangulation.n_active_cells(), false);
      for (const auto &cell : fixture.dof_handler_band.active_cell_iterators())
        if (cell->is_locally_owned())
          is_cut_cell[cell->active_cell_index()] =
            cell->active_fe_index() == NarrowBand::ActiveFEIndex::cut;

      // band of the candidate cells: cut cells and one layer of vertex neighbors
      const auto fe_collection_band = NarrowBand::create_layered_band_fe_collection<dim>(fe_degree);
      const auto fe_collection_cut  = NarrowBand::create_layered_cut_fe_collection<dim>(fe_degree);
      dealii::DoFHandler<dim> dof_handler_band(fixture.triangulation);
      dealii::DoFHandler<dim> dof_handler_cut(fixture.triangulation);
      NarrowBand::distribute_dofs_layered(
        is_cut_cell, 1, dof_handler_cut, fe_collection_cut, dof_handler_band, fe_collection_band);

      VectorType level_set_cut, level_set_band, level_set_exact;
      fixture.initialize_vector(dof_handler_cut, level_set_cut);
      fixture.initialize_vector(dof_handler_band, level_set_band);
      fixture.initialize_vector(dof_handler_band, level_set_exact);
      dealii::VectorTools::interpolate(fixture.mapping, dof_handler_cut, planar, level_set_cut);

      // constant velocity (displacement of 0.4 h within the time step)
      std::vector<double> velocity(dim, 0.);
      velocity[0] = 0.5;
      velocity[1] = -0.3;
      dealii::Functions::ConstantFunction<dim> velocity_function(velocity);
      const double                             time_step =
        0.1 / std::sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1]);

      dealii::Tensor<1, dim> displacement;
      for (unsigned int d = 0; d < dim; ++d)
        displacement[d] = time_step * velocity[d];
      const dealii::ScalarFunctionFromFunctionObject<dim> exact(
        [&](const dealii::Point<dim> &p) { return planar.value(p - displacement); });
      dealii::VectorTools::interpolate(fixture.mapping, dof_handler_band, exact, level_set_exact);

      // signs of the locally owned and ghost cells
      std::vector<int> cell_signs(fixture.triangulation.n_active_cells(), 0);
      for (const auto &cell : fixture.triangulation.active_cell_iterators())
        if (not cell->is_artificial())
          cell_signs[cell->active_cell_index()] = planar.value(cell->center()) > 0. ? 1 : -1;

      const dealii::ConditionalOStream               pcout(std::cout, false);
      NarrowBandSemiLagrangianAdvection<dim, number> advection(pcout);

      // (a) exact reproduction
      const auto statistics = advection.advect(dof_handler_cut,
                                               level_set_cut,
                                               dof_handler_band,
                                               level_set_band,
                                               cell_signs,
                                               velocity_function,
                                               0.,
                                               time_step);
      EXPECT_GT(statistics.n_nodes_outside, 0U);
      EXPECT_LT(statistics.n_nodes_outside, statistics.n_nodes);
      EXPECT_NEAR(statistics.max_displacement, 0.4, 1e-10);

      // nodal values of the locally owned candidate cells in the interior of the domain
      const auto for_each_interior_value = [&](const auto &function) {
        dealii::Vector<number> values(fe_collection_band[1].n_dofs_per_cell());
        dealii::Vector<number> values_exact(values.size());
        for (const auto &cell : dof_handler_band.active_cell_iterators())
          {
            if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
              continue;

            bool is_interior = true;
            for (unsigned int d = 0; d < dim; ++d)
              is_interior = is_interior and std::abs(cell->center()[d]) < 0.5;
            if (not is_interior)
              continue;

            cell->get_dof_values(level_set_band, values);
            cell->get_dof_values(level_set_exact, values_exact);
            for (unsigned int i = 0; i < values.size(); ++i)
              function(values[i], values_exact[i]);
          }
      };

      unsigned int n_interior_values = 0;
      for_each_interior_value([&](const double value, const double value_exact) {
        EXPECT_NEAR(value, value_exact, 1e-10);
        ++n_interior_values;
      });
      EXPECT_GT(dealii::Utilities::MPI::sum(n_interior_values, MPI_COMM_WORLD), 0U);

      // (b) flipped signs of all cells
      for (auto &sign : cell_signs)
        sign = -sign;
      advection.advect(dof_handler_cut,
                       level_set_cut,
                       dof_handler_band,
                       level_set_band,
                       cell_signs,
                       velocity_function,
                       0.,
                       time_step);

      unsigned int n_unchanged = 0, n_flipped = 0;
      for_each_interior_value([&](const double value, const double value_exact) {
        if (std::abs(value - value_exact) < 1e-10)
          ++n_unchanged;
        else if (std::abs(value + value_exact) < 1e-10)
          ++n_flipped;
        else
          ADD_FAILURE() << "unexpected value " << value << " (exact " << value_exact << ")";
      });

      return {dealii::Utilities::MPI::sum(n_unchanged, MPI_COMM_WORLD),
              dealii::Utilities::MPI::sum(n_flipped, MPI_COMM_WORLD)};
    }


    /**
     * Continuous level set, normal vector and curvature of the semi-Lagrangian narrow band on
     * [-1,1]^dim for the level-set function @p level_set_function, which is interpolated onto the
     * cut cells (without reinitialization). Returns the statistics of the continuous level set and
     * the maximum nodal errors of the continuous level set (with respect to
     * @p level_set_function), of the normal vector (with respect to @p exact_normal) and of the
     * curvature (with respect to @p exact_curvature, i.e., the curvature of the iso-surface
     * through the node) at the locally owned DoFs of the continuous fields.
     */
    template <int dim>
    std::pair<typename NarrowBandContinuousLevelSet<dim, number>::Statistics, std::array<number, 3>>
    compute_continuous_level_set(
      const dealii::Function<dim>                                             &level_set_function,
      const std::function<dealii::Tensor<1, dim>(const dealii::Point<dim> &)> &exact_normal,
      const std::function<number(const dealii::Point<dim> &)>                 &exact_curvature,
      const unsigned int                                                       fe_degree,
      const unsigned int                                                       n_refinements,
      const bool do_reinitialize = false)
    {
      dealii::parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
      dealii::GridGenerator::hyper_cube(triangulation, -1., 1.);
      triangulation.refine_global(n_refinements);

      ScratchData<dim, dim, number> scratch_data(MPI_COMM_WORLD, 0, true);
      scratch_data.set_mapping(std::make_shared<dealii::MappingQ<dim>>(1));

      NarrowBandData<number> narrow_band_data;
      narrow_band_data.continuous_level_set.enable = true;

      NormalVectorData<number> normal_vector_data;
      normal_vector_data.filter_parameter            = 0.;
      normal_vector_data.linear_solver.rel_tolerance = 1e-13;
      CurvatureData<number> curvature_data;
      curvature_data.filter_parameter            = 0.;
      curvature_data.linear_solver.rel_tolerance = 1e-13;

      NarrowBandLevelSetOperation<dim, number> operation(
        scratch_data,
        triangulation,
        narrow_band_data,
        fe_degree,
        std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim),
        &normal_vector_data,
        &curvature_data);
      operation.set_initial_condition(level_set_function, do_reinitialize);

      const auto *continuous_level_set = operation.get_continuous_level_set();
      EXPECT_NE(continuous_level_set, nullptr);
      const auto        &dof_handler = continuous_level_set->get_dof_handler();
      const unsigned int dof_idx     = continuous_level_set->get_dof_index();

      // exact nodal values
      const auto interpolate = [&](const std::function<number(const dealii::Point<dim> &)> &f) {
        VectorType vector;
        scratch_data.initialize_dof_vector(vector, dof_idx);
        dealii::VectorTools::interpolate(scratch_data.get_mapping(),
                                         dof_handler,
                                         dealii::ScalarFunctionFromFunctionObject<dim>(f),
                                         vector);
        return vector;
      };

      const VectorType level_set_exact =
        interpolate([&](const dealii::Point<dim> &p) { return level_set_function.value(p); });
      const VectorType        curvature_exact = interpolate(exact_curvature);
      std::vector<VectorType> normal_exact;
      for (unsigned int d = 0; d < dim; ++d)
        normal_exact.push_back(
          interpolate([&](const dealii::Point<dim> &p) { return exact_normal(p)[d]; }));

      const auto &level_set = continuous_level_set->get_level_set();
      const auto &normal    = continuous_level_set->get_normal_vector();
      const auto &curvature = continuous_level_set->get_curvature();

      std::array<number, 3> errors = {{0., 0., 0.}};
      for (unsigned int i = 0; i < level_set.locally_owned_size(); ++i)
        {
          errors[0] =
            std::max(errors[0],
                     std::abs(level_set.local_element(i) - level_set_exact.local_element(i)));

          number error_normal = 0.;
          for (unsigned int d = 0; d < dim; ++d)
            error_normal += dealii::Utilities::fixed_power<2>(normal.block(d).local_element(i) -
                                                              normal_exact[d].local_element(i));
          errors[1] = std::max(errors[1], std::sqrt(error_normal));

          errors[2] =
            std::max(errors[2],
                     std::abs(curvature.local_element(i) - curvature_exact.local_element(i)));
        }

      for (auto &error : errors)
        error = dealii::Utilities::MPI::max(error, MPI_COMM_WORLD);

      return {continuous_level_set->get_statistics(), errors};
    }
  } // namespace

  TEST(NarrowBandLevelSetTest, BernsteinLowerBound)
  {
    // quadratic q(t) = (t - 0.37)^2 + c on [0, 1] in the Bernstein basis: b_0 = q(0),
    // b_1 = q(0) + q'(0) / 2, b_2 = q(1); its minimum c lies between the coefficients, i.e., a
    // sampling of q can miss a negative minimum, while the bound must not
    const auto coefficients = [](const double c) {
      const double q0 = 0.37 * 0.37 + c, dq0 = -2. * 0.37, q1 = 0.63 * 0.63 + c;
      return std::vector<double>{q0, q0 + 0.5 * dq0, q1};
    };
    for (const double c : {1e-1, 1e-3, 1e-5})
      {
        const double bound = NarrowBand::bernstein_lower_bound(coefficients(c), 2, 1, 10);
        EXPECT_GT(bound, 0.);
        EXPECT_LE(bound, c);
      }
    for (const double c : {-1e-1, -1e-3, -1e-5})
      EXPECT_LE(NarrowBand::bernstein_lower_bound(coefficients(c), 2, 1, 10), 0.);

    // bilinear polynomial in two variables (coefficients: values at the corners, index
    // k_0 + 2 k_1): positive with the minimum 0.2 at a corner, and negative at one corner only
    EXPECT_NEAR(NarrowBand::bernstein_lower_bound({0.2, 1., 0.5, 2.}, 1, 2, 10), 0.2, 1e-14);
    EXPECT_LE(NarrowBand::bernstein_lower_bound({1., 1., 1., -1e-3}, 1, 2, 10), 0.);

    // the minimum bound used by the closed-interface correction agrees for the negative case
    double       upper = std::numeric_limits<double>::infinity();
    const double bound =
      NarrowBand::bernstein_minimum_bound(coefficients(-1e-3), 2, 1, 0, 12, upper);
    EXPECT_NEAR(std::min(bound, upper), -1e-3, 1e-6);
  }

  TEST(NarrowBandLevelSetTest, SemiLagrangianPlanar2D)
  {
    for (unsigned int degree = 1; degree <= 3; ++degree)
      {
        const auto [n_unchanged, n_flipped] = test_semi_lagrangian_planar<2>(degree);
        EXPECT_GT(n_unchanged, 0U);
        EXPECT_GT(n_flipped, 0U);
      }
  }

  TEST(NarrowBandLevelSetTest, SemiLagrangianZeroVelocity2D)
  {
    // with a vanishing velocity, the advected level set equals the old one also at the nodes on
    // the faces between the cut cells
    for (unsigned int degree = 1; degree <= 3; ++degree)
      EXPECT_LT(compute_semi_lagrangian_zero_velocity_error<2>(degree), 1e-12);
  }

  TEST(NarrowBandLevelSetTest, InterfacePointsCircle2D)
  {
    const auto result = test_interface_points_circle<2>();

    // the surface quadratures of the cells reproduce the seeded points, their weights sum up to
    // the length of the discrete interface
    EXPECT_LT(result.error_points, 1e-12);
    EXPECT_NEAR(result.length, 2. * dealii::numbers::PI * 0.3, 0.03);

    // seeded points: all points in cut cells, every cut cell contains points; the Gauss points of
    // neighboring cells closer than the minimum spacing h / (3 n) at their common face are removed
    // (observed: 4 of 40)
    EXPECT_GT(result.initial.n_points, 0U);
    EXPECT_EQ(result.initial.n_points_outside, 0U);
    EXPECT_EQ(result.initial.n_inserted_points, 0U);
    EXPECT_LE(result.initial.n_spacing_removed_points, 4U);
    EXPECT_EQ(result.initial.n_points_in_non_cut_cells, 0U);
    EXPECT_EQ(result.initial.n_cut_cells_without_points, 0U);

    // full rigid rotation: the points and their normal vectors return to their initial values
    // (RK4)
    EXPECT_LT(result.error_rotation, 1e-6);
    EXPECT_EQ(result.rotated.n_points, result.initial.n_points);
    EXPECT_EQ(result.n_owned_points_rotated, result.rotated.n_points);
    EXPECT_EQ(result.n_unique_points_rotated, result.rotated.n_points);
    EXPECT_EQ(result.rotated.n_spacing_removed_points, 0U);
    EXPECT_EQ(result.rotated.n_points_in_non_cut_cells, 0U);

    // larger circle: the initial points are not supported by its level set (|phi| = 0.4 h) and
    // removed; no points are inserted (the gaps are only filled by the interpolation between
    // neighboring points), and the interface is represented by the zero level set in all cut cells
    EXPECT_EQ(result.larger.n_unsupported_points,
              result.initial.n_points + result.initial.n_spacing_removed_points);
    EXPECT_EQ(result.larger.n_inserted_points, 0U);
    EXPECT_EQ(result.larger.n_points, 0U);
    EXPECT_GT(result.larger.n_cut_cells_without_points, 0U);

    // contraction: the compressed points closer than h / (3 n) to an older point are removed,
    // the remaining points lie on the contracted circle
    EXPECT_GT(result.contracted.n_spacing_removed_points, 0U);
    EXPECT_EQ(result.contracted.n_points_outside, 0U);
    EXPECT_EQ(result.contracted.n_points + result.contracted.n_spacing_removed_points,
              result.initial.n_points);
    // the minimum spacing h / (3 n) of the points of the same orientation bounds the number of
    // points on the piece of the circle in a cell (length < sqrt(2) h): 3 n sqrt(2) + 1 < 10
    EXPECT_LE(result.max_n_points_per_cell, 9U);
    EXPECT_LT(result.error_contraction, 0.01);
  }

  TEST(NarrowBandLevelSetTest, SemiLagrangianSubcycling2D)
  {
    // Rotating circle (quarter turn, geometric redistancing with the penalty at the advected
    // points, p = 1): the mean radial deviation hardly depends on the time step, with the update
    // in every time step (the circle is resolved; observed: -1.1066e-3 for dt = 0.01 and
    // -1.0949e-3 for dt = 0.001, i.e., 250 redistancings) and with sub-cycling (update, once the
    // displacement since the reference exceeds 0.5 h; observed: -1.8545e-3 for dt = 0.001,
    // where the last level set is evaluated from the reference without redistancing, and
    // -1.1066e-3 for dt = 0.01, where every time step is an update).
    const auto deviation = [](const number time_step, const number cfl) {
      return compute_rotating_circle_radial_deviation<2>(time_step, cfl);
    };
    const number reference   = deviation(0.01, 0.);
    const number small_steps = deviation(0.001, 0.);
    const number subcycling  = deviation(0.001, 0.5);
    const number large_steps = deviation(0.01, 0.5);

    if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << "rotating circle: mean radial deviation " << reference << " (dt = 0.01), "
                << small_steps << " (dt = 0.001), sub-cycling " << subcycling << " (dt = 0.001), "
                << large_steps << " (dt = 0.01)" << std::endl;

    EXPECT_LT(std::abs(reference), 2e-3);
    EXPECT_NEAR(small_steps, reference, 2e-5);
    EXPECT_LT(std::abs(subcycling), 2. * std::abs(reference));
    EXPECT_NEAR(large_steps, reference, 1e-12);
  }

  TEST(NarrowBandLevelSetTest, CharacteristicMap2D)
  {
    // Foot points at t = 0 of the nodes at t = 0.02 in the single-vortex flow (displacement up
    // to 0.64 h, 32^2 cells, p = 2). The error of the characteristic map (interpolation of the
    // displacement) does not grow with the number of time steps (observed: 1.39e-6 = 4.5e-5 h
    // for 20 steps and 1.49e-6 for 200 steps; the backward integration over all time steps is
    // exact up to 1e-13), the foot points of the vertices are the same for all cells (continuous
    // field), and no node is extrapolated.
    const CharacteristicMapResult coarse = compute_characteristic_map_errors(1e-3, 0.02);
    const CharacteristicMapResult fine   = compute_characteristic_map_errors(1e-4, 0.02);

    if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << "characteristic map: error " << coarse.error_map << " (20 steps), "
                << fine.error_map << " (200 steps); integration: " << coarse.error_integration
                << ", " << fine.error_integration << "; vertex mismatch "
                << std::max(coarse.max_vertex_mismatch, fine.max_vertex_mismatch) << std::endl;

    EXPECT_LT(coarse.error_map, 1e-5);
    EXPECT_LT(fine.error_map, 1e-5);
    EXPECT_LT(fine.error_map, 2. * coarse.error_map);
    EXPECT_LT(coarse.max_vertex_mismatch, 1e-14);
    EXPECT_LT(fine.max_vertex_mismatch, 1e-14);
    EXPECT_EQ(coarse.n_nodes_extrapolated, 0U);
    EXPECT_EQ(fine.n_nodes_extrapolated, 0U);
  }

  TEST(NarrowBandLevelSetTest, MergingCircles2D)
  {
    // Two circles merge (topology change): the advected interface points of the colliding sides
    // stop at the plane of the collision inside of the merged phase. Without the merge rule, they
    // pin spurious parts of the interface inside of the merged phase (observed: relative length
    // error 2.1e-1 at t = 0.4); the merge rule removes them, and the merged interface is accurate
    // (observed: 2.9e-4).
    const number error_without_rule = compute_merging_circles_length_error<2>(0.);
    const number error_with_rule    = compute_merging_circles_length_error<2>(0.05);

    if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << "merging: relative length error " << error_without_rule << " without, "
                << error_with_rule << " with the merge rule" << std::endl;

    EXPECT_GT(std::abs(error_without_rule), 2e-2);
    EXPECT_LT(std::abs(error_with_rule), 6e-3);
  }

  TEST(NarrowBandLevelSetTest, BreakupCircles2D)
  {
    // Two overlapping circles are squeezed towards their axis, and the neck pinches off
    // (topology change). Without the merge and break-up rules, the advected interface points of
    // the two sides of the neck and of the tips, which are pushed against each other at the axis,
    // remain there and keep parts of a thin film between the two parts by the subcell distance;
    // the break-up rule removes them (observed relative length errors at t = 0.6: 1.9e-2 without
    // and 1.5e-2 with the rule; 64^2 cells, dt = 0.005: 1.8e-2 and 6.9e-3).
    const number error_without_rule = compute_breakup_circles_length_error<2>(0.);
    const number error_with_rule    = compute_breakup_circles_length_error<2>(0.05);

    if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << "break-up: relative length error " << error_without_rule << " without, "
                << error_with_rule << " with the break-up rule" << std::endl;

    EXPECT_LT(std::abs(error_with_rule), std::abs(error_without_rule));
    EXPECT_LT(std::abs(error_with_rule), 2e-2);
  }

  TEST(NarrowBandLevelSetTest, TopologyChangeUniformVelocity2D)
  {
    // The merge rule is invariant under a superposed uniform velocity V, here along the plane of
    // the collision (V = -/+ e_y, the jump of the velocity stays aligned with the mesh as without
    // V): the candidates are selected by the ratio of the normal velocity difference and the
    // magnitude of the velocity difference. With the former condition (ratio of the normal
    // velocity difference and the speed), no point is a candidate for |V| > 0.97, and the
    // spurious parts of the interface remain. The errors are about as small as without V
    // (observed: -3.2e-5 and 4.8e-4, without V: 2.9e-4). Note: the break-up test (BreakupCircles2D)
    // is not suited for this check, since its error depends on the position of the configuration
    // relative to the mesh already without V (observed for shifts of the circles along the axis
    // by fractions of a cell: 1e-5 to 1.8e-1).
    for (const double velocity : {-1., 1.})
      {
        dealii::Tensor<1, 2> uniform_velocity;
        uniform_velocity[1] = velocity;
        const number error  = compute_merging_circles_length_error<2>(0.05, uniform_velocity);
        if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
          std::cout << "merging with V = " << velocity << ": " << error << std::endl;
        EXPECT_LT(std::abs(error), 6e-3);
      }
  }

  TEST(NarrowBandLevelSetTest, ClosedInterface)
  {
    // closed plane (a = 0): no correction, the level set on the faces to the cells above and below
    // the layer of cut cells is at least 0.1 / h = 0.4 away from zero
    for (const unsigned int fe_degree : {1U, 2U, 3U})
      {
        const auto result = test_closed_interface<2>(fe_degree, 0.);
        EXPECT_EQ(result.statistics.n_faces, 16U);
        EXPECT_EQ(result.statistics.n_lifted_faces, 0U);
        EXPECT_EQ(result.n_cells_behind_open_faces, 0U);
        EXPECT_EQ(result.statistics.max_correction, 0.);
        EXPECT_LT(result.max_change, 1e-14);
        EXPECT_NEAR(result.min_value, 0.4, 1e-12);
      }

    // perturbed plane (a = 0.2): the interface leaves the cut cells through faces to the cells
    // above and below; these faces are lifted, after which the level set has the sign of the
    // neighbor cell on the whole faces (minimum at least the offset 0.01 h) and is continuous;
    // there are no conflicting nodes. Maximum correction: 0.41 h at the bottom faces (minimum
    // -0.4 h, lifted to 0.01 h).
    for (const unsigned int fe_degree : {1U, 2U, 3U})
      {
        const auto result = test_closed_interface<2>(fe_degree, 0.2);
        EXPECT_EQ(result.statistics.n_faces, 16U);
        EXPECT_GT(result.statistics.n_lifted_faces, 0U);
        EXPECT_EQ(result.n_cells_behind_open_faces, result.statistics.n_lifted_faces);
        EXPECT_EQ(result.statistics.n_conflicting_dofs, 0U);
        EXPECT_EQ(result.statistics.n_open_faces, 0U);
        EXPECT_NEAR(result.statistics.max_correction, 0.41, 1e-3);
        EXPECT_GT(result.min_value, 0.01 - 1e-6);
        EXPECT_LT(result.jump, 1e-12);
      }

    // parabola phi = y - 0.25 + 0.5 (x - 0.125)^2 (p = 2, represented exactly): it touches the
    // upper face of the cell [0, 0.25] at its midpoint and crosses the lower faces for
    // |x - 0.125| > 1/sqrt(2), i.e., on the three faces [-1, -0.75], [-0.75, -0.5] and [0.75, 1].
    // Only these are lifted; the touching face and all upper faces keep their values.
    {
      const auto result = test_closed_interface<2>(2, 0., [](const dealii::Point<2> &p) {
        return p[1] - 0.25 + 0.5 * (p[0] - 0.125) * (p[0] - 0.125);
      });
      EXPECT_EQ(result.statistics.n_lifted_faces, 3U);
      EXPECT_EQ(result.n_cells_behind_open_faces, 3U);
      EXPECT_EQ(result.statistics.n_open_faces, 0U);
      EXPECT_EQ(result.max_change_top, 0.);
      EXPECT_GE(result.min_value, -1e-14);
      EXPECT_LT(result.jump, 1e-12);
    }

    // 3D (a = 0.2, p = 2): the nodes of the edges are shared by the faces of adjacent cells
    {
      const auto result = test_closed_interface<3>(2, 0.2);
      EXPECT_EQ(result.statistics.n_faces, 128U);
      EXPECT_GT(result.statistics.n_lifted_faces, 0U);
      EXPECT_EQ(result.statistics.n_conflicting_dofs, 0U);
      EXPECT_EQ(result.statistics.n_open_faces, 0U);
      EXPECT_GT(result.min_value, 0.01 - 1e-6);
      EXPECT_LT(result.jump, 1e-12);
    }
  }

  TEST(NarrowBandLevelSetTest, ContinuousLevelSetPlanar2D)
  {
    // A planar level set is reproduced exactly by the interpolation (it belongs to the continuous
    // space), its normal vector is constant and its curvature vanishes.
    dealii::Tensor<1, 2> normal;
    normal[0] = 0.8;
    normal[1] = -0.6;
    const dealii::ScalarFunctionFromFunctionObject<2> planar(
      [&](const dealii::Point<2> &p) { return normal * p - 0.1037; });

    for (unsigned int degree = 1; degree <= 3; ++degree)
      {
        const auto [statistics, errors] = compute_continuous_level_set<2>(
          planar,
          [&](const dealii::Point<2> &) { return normal; },
          [](const dealii::Point<2> &) { return 0.; },
          degree,
          3);

        EXPECT_LT(errors[0], 1e-11);
        EXPECT_LT(errors[1], 1e-11);
        EXPECT_LT(errors[2], 1e-9);
        EXPECT_NEAR(statistics.interface_measure, 2. / 0.8, 1e-10);
        EXPECT_LT(std::abs(statistics.min_curvature), 1e-9);
        EXPECT_LT(std::abs(statistics.max_curvature), 1e-9);
      }
  }

  TEST(NarrowBandLevelSetTest, ContinuousLevelSetCircle2D)
  {
    // reinitialized signed distance function of a circle (positive inside), i.e., the DG level set
    // is discontinuous across the faces of the cut cells; exact curvature 1/r of the iso-lines and
    // inner unit normal
    const dealii::Point<2>                            center(0.031, -0.027);
    const double                                      radius = 0.5;
    const dealii::ScalarFunctionFromFunctionObject<2> circle(
      [&](const dealii::Point<2> &p) { return radius - p.distance(center); });
    const auto exact_normal = [&](const dealii::Point<2> &p) {
      const dealii::Tensor<1, 2> r = center - p;
      return r / r.norm();
    };
    const auto exact_curvature = [&](const dealii::Point<2> &p) { return 1. / p.distance(center); };

    // nodal errors of the level set and the normal vector, maximum and mean relative error of the
    // curvature on the interface
    std::vector<std::array<double, 4>> errors;
    for (const unsigned int n_refinements : {4U, 5U})
      {
        const auto [statistics, nodal_errors] = compute_continuous_level_set<2>(
          circle, exact_normal, exact_curvature, 2, n_refinements, true /*reinitialize*/);

        const double h = 2. / dealii::Utilities::pow(2, n_refinements);
        EXPECT_NEAR(statistics.interface_measure, 2. * dealii::numbers::PI * radius, 1e-3 * h);

        errors.push_back({{nodal_errors[0],
                           nodal_errors[1],
                           std::max(std::abs(statistics.min_curvature * radius - 1.),
                                    std::abs(statistics.max_curvature * radius - 1.)),
                           std::abs(statistics.mean_curvature * radius - 1.)}});
      }

    // (observed for 16^2 and 32^2 cells: 6.1e-4 and 4.4e-5, 2.8e-2 and 4.0e-3, 3.7e-2 and
    // 2.2e-2, 1.8e-4 and 6.5e-4; the nodal errors include the layer cells; the error of the mean
    // curvature is small on both meshes, but does not decrease monotonically)
    const std::array<double, 4> tolerances = {{1e-3, 4e-2, 5e-2, 1e-3}};
    for (unsigned int i = 0; i < 4; ++i)
      {
        EXPECT_LT(errors[0][i], tolerances[i]);
        EXPECT_LT(errors[1][i], i < 3 ? errors[0][i] : tolerances[i]);
      }
  }

  TEST(NarrowBandLevelSetTest, InterpolateToContinuousField2D)
  {
    // Handover of the narrow-band level set (FE_DGQ, p = 2) to a continuous FE_Q level set in the
    // whole domain (e.g., for a cutDG flow solver): on the stored cells, the nodal values
    // interpolate the narrow-band polynomial, i.e., the nodal values are exact at the nodes of
    // the narrow band (FE_Q, p = 1: vertices) and the error with respect to the exact signed
    // distance is the interpolation error O(h^3) of the narrow band otherwise (FE_Q, p = 3); on
    // the other cells, the values are s_K 3 h. The classification of the cells (MeshClassifier) is
    // identical to the one of the interpolated exact level set.
    const dealii::Point<2>                            center(0.031, -0.027);
    const double                                      radius = 0.5;
    const dealii::ScalarFunctionFromFunctionObject<2> circle(
      [&](const dealii::Point<2> &p) { return radius - p.distance(center); });

    for (const unsigned int fe_degree_q : {1U, 3U})
      {
        std::vector<double> errors;
        for (const unsigned int n_refinements : {4U, 5U})
          {
            dealii::parallel::distributed::Triangulation<2> triangulation(MPI_COMM_WORLD);
            dealii::GridGenerator::hyper_cube(triangulation, -1., 1.);
            triangulation.refine_global(n_refinements);
            const double h = 2. / dealii::Utilities::pow(2, n_refinements);

            ScratchData<2, 2, number> scratch_data(MPI_COMM_WORLD, 0, true);
            const dealii::MappingQ<2> mapping(1);
            scratch_data.set_mapping(std::make_shared<dealii::MappingQ<2>>(1));

            NarrowBandData<number>                 narrow_band_data;
            NarrowBandLevelSetOperation<2, number> operation(
              scratch_data,
              triangulation,
              narrow_band_data,
              2,
              std::make_shared<dealii::Functions::ZeroFunction<2>>(2));
            operation.set_initial_condition(circle, false);

            // continuous level set in the whole domain
            const dealii::FE_Q<2> fe_q(fe_degree_q);
            dealii::DoFHandler<2> dof_handler(triangulation);
            dof_handler.distribute_dofs(fe_q);
            const auto make_vector = [&]() {
              return VectorType(dof_handler.locally_owned_dofs(),
                                dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
                                MPI_COMM_WORLD);
            };

            VectorType level_set = make_vector();
            NarrowBand::interpolate_to_continuous_field<2, number>(
              operation.get_dof_handler_cut(),
              operation.get_level_set(),
              dof_handler,
              [&](const dealii::Triangulation<2>::active_cell_iterator &cell) {
                const int sign = operation.get_cell_signs()[cell->active_cell_index()];
                EXPECT_NE(sign, 0);
                return sign * 3. * h;
              },
              level_set);

            VectorType level_set_exact = make_vector();
            dealii::VectorTools::interpolate(mapping, dof_handler, circle, level_set_exact);
            level_set_exact.update_ghost_values();

            // nodal errors on the stored cells, values on the other cells
            double                                       error = 0.;
            std::vector<dealii::types::global_dof_index> dof_indices(fe_q.n_dofs_per_cell());
            for (const auto &cell : dof_handler.active_cell_iterators())
              {
                if (not cell->is_locally_owned())
                  continue;
                cell->get_dof_indices(dof_indices);
                const bool is_stored =
                  cell->as_dof_handler_iterator(operation.get_dof_handler_cut())
                    ->get_fe()
                    .n_dofs_per_cell() > 0;
                for (const auto index : dof_indices)
                  {
                    const double value = level_set(index), value_exact = level_set_exact(index);
                    if (is_stored)
                      error = std::max(error, std::abs(value - value_exact));
                    // the sign is correct away from the interface
                    if (std::abs(value_exact) > 0.1 * h)
                      EXPECT_GT(value * value_exact, 0.) << "at DoF " << index;
                  }
                if (not is_stored)
                  for (const auto index : dof_indices)
                    {
                      // values s_K 3 h or nodal values of an adjacent stored cell
                      EXPECT_GE(std::abs(level_set(index)), 0.5 * h);
                      EXPECT_GT(level_set(index) * level_set_exact(index), 0.);
                    }
              }
            errors.push_back(dealii::Utilities::MPI::max(error, MPI_COMM_WORLD));

            // identical classification of the cells
            dealii::NonMatching::MeshClassifier<2> classifier(dof_handler, level_set);
            dealii::NonMatching::MeshClassifier<2> classifier_exact(dof_handler, level_set_exact);
            classifier.reclassify();
            classifier_exact.reclassify();
            unsigned int n_different = 0, n_intersected = 0;
            for (const auto &cell : triangulation.active_cell_iterators())
              if (cell->is_locally_owned())
                {
                  n_different += classifier.location_to_level_set(cell) !=
                                 classifier_exact.location_to_level_set(cell);
                  n_intersected += classifier.location_to_level_set(cell) ==
                                   dealii::NonMatching::LocationToLevelSet::intersected;
                }
            EXPECT_EQ(dealii::Utilities::MPI::sum(n_different, MPI_COMM_WORLD), 0U);
            EXPECT_GT(dealii::Utilities::MPI::sum(n_intersected, MPI_COMM_WORLD), 0U);
          }

        if (fe_degree_q == 1)
          {
            // nodes of the narrow band
            EXPECT_LT(errors[0], 1e-14);
            EXPECT_LT(errors[1], 1e-14);
          }
        else
          {
            // interpolation error of the narrow band (p = 2): O(h^3) (observed for 16^2 and 32^2
            // cells: 4.7e-4 and 2.5e-5)
            EXPECT_LT(errors[0], 1e-3);
            EXPECT_LT(errors[1], errors[0] / 5.);
          }
      }
  }

  TEST(NarrowBandLevelSetTest, RestartReproducesContinuedRun2D)
  {
    // The restarted simulation continues exactly as the simulation, which saved the state,
    // without and with sub-cycling (characteristic map; the restart between two updates of the
    // reference).
    {
      NarrowBandData<number> data;
      EXPECT_EQ(compute_restart_difference<2>(data, 0.01, 6, 6, "restart_test_semi_lagrangian"),
                0.);
    }
    {
      NarrowBandData<number> data;
      data.level_set_update_cfl = 0.5;
      EXPECT_EQ(compute_restart_difference<2>(data, 0.002, 7, 9, "restart_test_subcycling"), 0.);
    }
  }
} // namespace MeltPoolDG::LevelSet

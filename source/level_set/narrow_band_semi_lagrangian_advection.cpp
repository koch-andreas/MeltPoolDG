#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/grid/grid_tools.h>

#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/vector.h>

#include <deal.II/non_matching/quadrature_generator.h>

#include <deal.II/numerics/rtree.h>

#include <meltpooldg/level_set/narrow_band_closest_point_tools.hpp>
#include <meltpooldg/level_set/narrow_band_interface_search.hpp>
#include <meltpooldg/level_set/narrow_band_semi_lagrangian_advection.hpp>
#include <meltpooldg/level_set/narrow_band_utilities.hpp>
#include <meltpooldg/utilities/journal.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  template <int dim, typename number>
  NarrowBandSemiLagrangianAdvection<dim, number>::NarrowBandSemiLagrangianAdvection(
    const dealii::ConditionalOStream &pcout)
    : pcout(pcout)
  {}

  template <int dim, typename number>
  typename NarrowBandSemiLagrangianAdvection<dim, number>::Statistics
  NarrowBandSemiLagrangianAdvection<dim, number>::advect(
    const dealii::DoFHandler<dim> &dof_handler_cut,
    const VectorType              &level_set_cut,
    const dealii::DoFHandler<dim> &dof_handler_band,
    VectorType                    &level_set_band,
    const std::vector<int>        &cell_signs,
    dealii::Function<dim>         &velocity,
    const number                   time,
    const number                   time_step,
    const unsigned int             n_substeps) const
  {
    AssertThrow(velocity.n_components == dim,
                dealii::ExcMessage("The velocity function needs dim components."));
    AssertThrow(n_substeps > 0, dealii::ExcMessage("At least one substep is required."));

    // backward integration of the characteristic dx/dt = u(x, t) from t^{n+1} to t^n with the
    // classical fourth-order Runge-Kutta method
    const number old_time = velocity.get_time();
    const auto   u        = [&](const dealii::Point<dim> &x, const number t) {
      velocity.set_time(t);
      dealii::Tensor<1, dim> result;
      for (unsigned int d = 0; d < dim; ++d)
        result[d] = velocity.value(x, d);
      return result;
    };
    const auto foot_point = [&](const typename dealii::DoFHandler<dim>::active_cell_iterator &,
                                const dealii::Point<dim> &,
                                const dealii::Point<dim> &x) {
      const number       h = -time_step / n_substeps;
      dealii::Point<dim> y = x;
      for (unsigned int s = 0; s < n_substeps; ++s)
        {
          const number t1 = time + time_step + s * h;
          const auto   k1 = u(y, t1);
          const auto   k2 = u(y + 0.5 * h * k1, t1 + 0.5 * h);
          const auto   k3 = u(y + 0.5 * h * k2, t1 + 0.5 * h);
          const auto   k4 = u(y + h * k3, t1 + h);
          y += (h / 6.) * (k1 + 2. * k2 + 2. * k3 + k4);
        }
      return y;
    };

    const Statistics statistics = advect(
      dof_handler_cut, level_set_cut, dof_handler_band, level_set_band, cell_signs, foot_point);

    velocity.set_time(old_time);

    return statistics;
  }

  template <int dim, typename number>
  typename NarrowBandSemiLagrangianAdvection<dim, number>::Statistics
  NarrowBandSemiLagrangianAdvection<dim, number>::advect(
    const dealii::DoFHandler<dim> &dof_handler_cut,
    const VectorType              &level_set_cut,
    const dealii::DoFHandler<dim> &dof_handler_band,
    VectorType                    &level_set_band,
    const std::vector<int>        &cell_signs,
    const FootPointFunction       &foot_point) const
  {
    using namespace NarrowBand;
    using namespace NarrowBand::internal;

    AssertDimension(cell_signs.size(), dof_handler_band.get_triangulation().n_active_cells());
    AssertThrow(not dof_handler_cut.get_triangulation().has_hanging_nodes(),
                dealii::ExcMessage("The semi-Lagrangian advection does not support hanging "
                                   "nodes."));

    const auto &fe_cut = dof_handler_cut.get_fe_collection()[ActiveFEIndex::cut];
    AssertThrow(fe_cut.n_dofs_per_cell() > 0,
                dealii::ExcMessage("The semi-Lagrangian advection requires the cut DoFHandler."));

    const unsigned int n_dofs   = fe_cut.n_dofs_per_cell();
    const MPI_Comm     mpi_comm = dof_handler_cut.get_mpi_communicator();

    // cut cells of all processes in the region of the locally owned candidate cells, enlarged by
    // the search radius of the foot points (the displacement since the reference is below one
    // cell, and the closest points on the interface are searched among the nearest quadrature
    // points, which are within a few cells of the foot point)
    const NarrowBandInterfaceSearch<dim, number> interface_search(dof_handler_cut,
                                                                  level_set_cut,
                                                                  dof_handler_band,
                                                                  search_radius_factor);
    const auto                                  &cut_cells = interface_search.get_cut_cells();
    const auto                                  &basis     = interface_search.get_basis();

    Statistics statistics;

    // no interface on any process (consistent on all processes, which take part in the
    // collective communication below)
    if (not interface_search.has_global_interface())
      return statistics;

    // closest point on the interface: first-order Taylor expansion of the level set from the
    // closest point y (its sign is used, if the sign of the cell is unknown) and the distance
    // d = |x - y| + |phi(y)| / |grad phi(y)| (estimate of the closest-point search). The distance
    // is not scaled by |grad phi(y)|: the reference is a signed distance (it is redistanced at
    // every update), and where it is not, e.g., on the interface of a filament thinner than about
    // two cells (|grad phi| between 0.7 and 1.7), the scaling would carry this error to all nodes,
    // whose foot points leave the cut cells.
    const auto closest_point = [&](const dealii::Point<dim> &x) {
      const auto result = interface_search.closest_point(x);
      return std::make_pair(result.value + result.gradient * (x - result.point), result.distance);
    };

    const auto is_inside = [](const dealii::Point<dim> &unit_point, const double tolerance) {
      for (unsigned int d = 0; d < dim; ++d)
        if (unit_point[d] < -tolerance or unit_point[d] > 1. + tolerance)
          return false;
      return true;
    };

    // cells sharing a vertex (for the location of the foot points in the cells, which are not
    // cut)
    const auto vertex_to_cells =
      dealii::GridTools::vertex_to_cell_map(dof_handler_band.get_triangulation());

    // 3) Evaluation of the back-traced level set at the nodes of the locally owned candidate cells.
    // The foot point and the value of a node shared by several cells are the same (continuous
    // level set and characteristic map): each node is evaluated once (cache of the values by the
    // rounded coordinates of the node).
    double min_cell_size = std::numeric_limits<double>::max();
    for (const auto &cell : dof_handler_band.active_cell_iterators())
      if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
        min_cell_size = std::min(min_cell_size, cell->minimum_vertex_distance());
    const double node_resolution = 1e-6 * min_cell_size;
    struct NodeHash
    {
      std::size_t
      operator()(const std::array<long long, dim> &key) const
      {
        std::size_t hash = 0;
        for (const auto k : key)
          hash = hash * 1000003u ^ std::hash<long long>()(k);
        return hash;
      }
    };
    std::unordered_map<std::array<long long, dim>, number, NodeHash> node_values;

    for (const auto &cell : dof_handler_band.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        AssertThrow(cell->get_fe().has_support_points() and
                      cell->get_fe().n_dofs_per_cell() == n_dofs,
                    dealii::ExcMessage("The semi-Lagrangian advection requires the same nodal "
                                       "element on all candidate cells."));
        AssertThrow(interface_search.has_interface(),
                    dealii::ExcMessage(
                      "No cut cells in the region of the candidate cells of this "
                      "process (search radius of the semi-Lagrangian advection)."));

        const auto              &unit_support_points = cell->get_fe().get_unit_support_points();
        const AffineCellMap<dim> map(cell);
        dealii::Vector<number>   values(n_dofs);

        // cells sharing a vertex with the candidate cell (including the cell itself)
        std::vector<typename dealii::Triangulation<dim>::active_cell_iterator> neighborhood;
        for (const unsigned int v : cell->vertex_indices())
          for (const auto &other : vertex_to_cells[cell->vertex_index(v)])
            if (std::find(neighborhood.begin(), neighborhood.end(), other) == neighborhood.end())
              neighborhood.push_back(other);

        for (unsigned int i = 0; i < n_dofs; ++i)
          {
            const dealii::Point<dim>   x = map.to_real(unit_support_points[i]);
            std::array<long long, dim> key;
            for (unsigned int d = 0; d < dim; ++d)
              key[d] = std::llround(x[d] / node_resolution);
            if (const auto node = node_values.find(key); node != node_values.end())
              {
                values[i] = node->second;
                continue;
              }

            const dealii::Point<dim> x_foot = foot_point(cell, unit_support_points[i], x);

            ++statistics.n_nodes;
            statistics.max_displacement =
              std::max<number>(statistics.max_displacement, x.distance(x_foot) / map.cell_size);

            // (a) foot point in a cut cell: polynomial of the cut cell. On the common boundary of
            // several cut cells, the cell of the node is preferred: the level set may jump across
            // the faces, and a vanishing displacement reproduces the old polynomial.
            const int located_cell = interface_search.locate(x_foot, map.origin, map.cell_size);
            if (located_cell >= 0)
              {
                const auto            &cut_cell = cut_cells[located_cell];
                double                 value    = 0.;
                dealii::Tensor<1, dim> gradient;
                basis.evaluate(
                  cut_cell.values, cut_cell.map.to_unit(x_foot), value, gradient, nullptr);
                values[i]        = value;
                node_values[key] = value;
                continue;
              }

            // (b) foot point in a cell, which is not cut: distance to the interface with the sign
            // of the cell
            ++statistics.n_nodes_outside;
            const auto [taylor_value, distance] = closest_point(x_foot);

            int sign = 0;
            for (const auto &other : neighborhood)
              if (is_inside(AffineCellMap<dim>(other).to_unit(x_foot), 1e-10))
                {
                  sign = cell_signs[other->active_cell_index()];
                  break;
                }

            if (sign == 0)
              {
                // not located or unknown sign: sign of the Taylor expansion
                ++statistics.n_nodes_not_located;
                values[i] = (taylor_value >= 0. ? 1. : -1.) * distance;
              }
            else
              values[i] = sign * distance;
            node_values[key] = values[i];
          }

        cell->set_dof_values(values, level_set_band);
      }

    statistics.n_nodes         = dealii::Utilities::MPI::sum(statistics.n_nodes, mpi_comm);
    statistics.n_nodes_outside = dealii::Utilities::MPI::sum(statistics.n_nodes_outside, mpi_comm);
    statistics.n_nodes_not_located =
      dealii::Utilities::MPI::sum(statistics.n_nodes_not_located, mpi_comm);
    statistics.max_displacement =
      dealii::Utilities::MPI::max(statistics.max_displacement, mpi_comm);

    {
      std::ostringstream str;
      str << "semi-Lagrangian advection: " << statistics.n_nodes << " nodes ("
          << statistics.n_nodes_outside << " foot points outside of the cut cells";
      if (statistics.n_nodes_not_located > 0)
        str << ", " << statistics.n_nodes_not_located << " not located";
      str << "), max. displacement / h: " << std::scientific << std::setprecision(2)
          << statistics.max_displacement;
      Journal::print_line(pcout, str.str(), "narrow_band");
    }

    return statistics;
  }

  template class NarrowBandSemiLagrangianAdvection<1, double>;
  template class NarrowBandSemiLagrangianAdvection<2, double>;
  template class NarrowBandSemiLagrangianAdvection<3, double>;
} // namespace MeltPoolDG::LevelSet

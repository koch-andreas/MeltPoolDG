#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/utilities.h>

#include <deal.II/fe/fe_values.h>

#include <deal.II/grid/cell_id.h>

#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/non_matching/quadrature_generator.h>

#include <deal.II/numerics/rtree.h>

#include <meltpooldg/level_set/narrow_band_closest_point_tools.hpp>
#include <meltpooldg/level_set/narrow_band_interface_points.hpp>
#include <meltpooldg/utilities/journal.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <utility>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  using NarrowBand::internal::AffineCellMap;

  namespace
  {
    /**
     * Signed distance of @p x to the flat patches of the points (segments in 2D, disks in 3D of
     * the radius @p radius, orthogonal to the normal vectors), using the 8 (2D) or 24 (3D) nearest
     * points of @p tree (NarrowBand::internal::n_nearest_interface_points()). The sign is the side
     * of the closest patch (positive in the direction of its normal vector). If the closest point
     * of the closest patch lies on its edge, i.e., @p x does not lie in front of the patch (e.g.,
     * beyond the open end of a chain of points), the side of the patch is not defined, and the
     * sign is @p fallback_sign (if not zero).
     */
    template <int dim, typename number, typename TreeType>
    number
    signed_distance_to_patches(const dealii::Point<dim>                  &x,
                               const double                               radius,
                               const TreeType                            &tree,
                               const std::vector<dealii::Tensor<1, dim>> &normals,
                               const double                               fallback_sign)
    {
      constexpr unsigned int n_nearest = NarrowBand::internal::n_nearest_interface_points<dim>();

      std::vector<std::pair<dealii::Point<dim>, unsigned int>> nearest;
      tree.query(boost::geometry::index::nearest(x, n_nearest), std::back_inserter(nearest));

      double min_distance = std::numeric_limits<double>::max();
      double sign         = 0.;
      for (const auto &[point, k] : nearest)
        {
          const dealii::Tensor<1, dim> d                = x - point;
          const double                 normal_distance  = normals[k] * d;
          const double                 tangent_distance = (d - normal_distance * normals[k]).norm();
          const double                 distance =
            std::sqrt(normal_distance * normal_distance +
                      dealii::Utilities::fixed_power<2>(std::max(0., tangent_distance - radius)));
          if (distance < min_distance)
            {
              min_distance = distance;
              sign         = normal_distance > 0. ? 1. : (normal_distance < 0. ? -1. : 0.);
              if (tangent_distance > radius and fallback_sign != 0.)
                sign = fallback_sign;
            }
        }

      return nearest.empty() ? 0. : sign * min_distance;
    }
  } // namespace

  template <int dim, typename number>
  NarrowBandInterfacePoints<dim, number>::NarrowBandInterfacePoints(
    const dealii::ConditionalOStream &pcout,
    const double                      unresolved_distance,
    const double                      support_tolerance,
    const double                      merge_distance,
    const double                      patch_radius,
    const double                      ghost_distance)
    : pcout(pcout)
    , unresolved_distance(unresolved_distance)
    , support_tolerance(support_tolerance)
    , merge_distance(merge_distance)
    , patch_radius(patch_radius)
    , ghost_distance(ghost_distance)
  {
    AssertThrow(ghost_distance > unresolved_distance,
                dealii::ExcMessage("The ghost distance of the interface points must exceed the "
                                   "unresolved distance."));
    AssertThrow(unresolved_distance >= 0. and support_tolerance > 0. and merge_distance >= 0. and
                  patch_radius > 0.,
                dealii::ExcMessage("The unresolved distance and the merge distance must not be "
                                   "negative, and the support tolerance and the patch radius must "
                                   "be positive."));
  }

  template <int dim, typename number>
  template <typename CellIteratorType, typename QuadratureGeneratorType>
  void
  NarrowBandInterfacePoints<dim, number>::pack_surface_points(
    const CellIteratorType                                &cell,
    QuadratureGeneratorType                               &quadrature_generator,
    std::vector<double>                                   &data,
    const std::function<bool(const dealii::Point<dim> &)> &accept)
  {
    quadrature_generator.generate(cell);
    const auto &quadrature = quadrature_generator.get_surface_quadrature();
    if (quadrature.size() == 0)
      return;

    // n = J^{-T} n_ref / |J^{-T} n_ref|
    const AffineCellMap<dim> map(cell);
    for (unsigned int q = 0; q < quadrature.size(); ++q)
      {
        const dealii::Point<dim>     point = map.to_real(quadrature.point(q));
        const dealii::Tensor<1, dim> normal =
          map.inverse_jacobian_transposed * quadrature.normal_vector(q);
        const double norm = normal.norm();

        if (accept and not accept(point))
          continue;

        for (unsigned int d = 0; d < dim; ++d)
          data.push_back(point[d]);
        for (unsigned int d = 0; d < dim; ++d)
          data.push_back(normal[d] / norm);
      }
  }

  template <int dim, typename number>
  unsigned int
  NarrowBandInterfacePoints<dim, number>::append_points(const std::vector<double> &local_data)
  {
    AssertDimension(points.size(), n_owned);
    AssertDimension(local_data.size() % (2 * dim), 0);

    const unsigned int rank  = dealii::Utilities::MPI::this_mpi_process(mpi_comm);
    unsigned int       index = 0;
    for (std::size_t k = 0; k < local_data.size();)
      {
        dealii::Point<dim>     point;
        dealii::Tensor<1, dim> normal;
        for (unsigned int d = 0; d < dim; ++d)
          point[d] = local_data[k++];
        for (unsigned int d = 0; d < dim; ++d)
          normal[d] = local_data[k++];

        points.push_back(point);
        normals.push_back(normal);
        ids.push_back(Id{{generation, rank, index++}});
      }
    n_owned = points.size();

    return dealii::Utilities::MPI::sum(index, mpi_comm);
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::clear_ghosts()
  {
    points.resize(n_owned);
    normals.resize(n_owned);
    ids.resize(n_owned);
    if (approach.size() > n_owned)
      approach.resize(n_owned);
    if (inner_approach.size() > n_owned)
      inner_approach.resize(n_owned);
    ghost_send_indices.clear();
    ghost_ranges.clear();
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::update_regions(const dealii::DoFHandler<dim> &dof_handler)
  {
    remote_regions.clear();
    if (dealii::Utilities::MPI::n_mpi_processes(mpi_comm) == 1)
      return;

    double max_cell_size = 0.;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
        max_cell_size = std::max(max_cell_size, cell->minimum_vertex_distance());
    max_cell_size = dealii::Utilities::MPI::max(max_cell_size, mpi_comm);

    // tiles of 8^dim cells
    const double                                              tile_size = 8. * max_cell_size;
    std::map<std::array<long, dim>, dealii::BoundingBox<dim>> tiles;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
        {
          const auto            box    = cell->bounding_box();
          const auto            center = box.center();
          std::array<long, dim> index;
          for (unsigned int d = 0; d < dim; ++d)
            index[d] = static_cast<long>(std::floor(center[d] / tile_size));
          const auto tile = tiles.find(index);
          if (tile == tiles.end())
            tiles.emplace(index, box);
          else
            tile->second.merge_with(box);
        }

    std::vector<dealii::BoundingBox<dim>> local_region;
    for (auto &[index, box] : tiles)
      {
        box.extend(ghost_distance * max_cell_size);
        local_region.push_back(box);
      }

    const unsigned int this_rank = dealii::Utilities::MPI::this_mpi_process(mpi_comm);
    const auto         regions   = dealii::Utilities::MPI::all_gather(mpi_comm, local_region);
    for (unsigned int rank = 0; rank < regions.size(); ++rank)
      if (rank != this_rank)
        for (const auto &box : regions[rank])
          remote_regions.emplace_back(box, rank);
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::exchange_ghosts(const bool with_approach)
  {
    AssertDimension(points.size(), n_owned);
    ghost_send_indices.clear();
    ghost_ranges.clear();
    if (dealii::Utilities::MPI::n_mpi_processes(mpi_comm) == 1)
      return;

    // owned points in the regions of the other processes
    const auto                                  region_tree = dealii::pack_rtree(remote_regions);
    std::map<unsigned int, std::vector<double>> send_data;
    std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>> regions;
    std::vector<unsigned int>                                      ranks;
    for (unsigned int k = 0; k < n_owned; ++k)
      {
        regions.clear();
        region_tree.query(boost::geometry::index::intersects(points[k]),
                          std::back_inserter(regions));
        ranks.clear();
        for (const auto &region : regions)
          ranks.push_back(region.second);
        std::sort(ranks.begin(), ranks.end());
        ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
        for (const unsigned int rank : ranks)
          {
            auto &data = send_data[rank];
            for (unsigned int d = 0; d < dim; ++d)
              data.push_back(points[k][d]);
            for (unsigned int d = 0; d < dim; ++d)
              data.push_back(normals[k][d]);
            for (const unsigned int i : ids[k])
              data.push_back(i);
            if (with_approach)
              {
                data.push_back(approach.size() == n_owned ? approach[k] : 0.);
                data.push_back(inner_approach.size() == n_owned ? inner_approach[k] : 0.);
              }
            ghost_send_indices[rank].push_back(k);
          }
      }

    if (with_approach)
      {
        approach.resize(n_owned, 0.);
        inner_approach.resize(n_owned, 0.);
      }

    const unsigned int entries = 2 * dim + 3 + (with_approach ? 2 : 0);
    for (const auto &[rank, data] : dealii::Utilities::MPI::some_to_some(mpi_comm, send_data))
      {
        AssertDimension(data.size() % entries, 0);
        const unsigned int begin = points.size();
        for (std::size_t k = 0; k < data.size();)
          {
            dealii::Point<dim>     point;
            dealii::Tensor<1, dim> normal;
            Id                     id;
            for (unsigned int d = 0; d < dim; ++d)
              point[d] = data[k++];
            for (unsigned int d = 0; d < dim; ++d)
              normal[d] = data[k++];
            for (auto &i : id)
              i = static_cast<unsigned int>(data[k++]);
            points.push_back(point);
            normals.push_back(normal);
            ids.push_back(id);
            if (with_approach)
              {
                approach.push_back(data[k++]);
                inner_approach.push_back(data[k++]);
              }
          }
        ghost_ranges[rank] = {begin, static_cast<unsigned int>(points.size())};
      }
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::exchange_ghost_flags(const std::vector<char> &own_flags,
                                                               std::vector<char> &ghost_flags) const
  {
    AssertDimension(own_flags.size(), n_owned);
    ghost_flags.assign(points.size() - n_owned, 0);
    if (dealii::Utilities::MPI::n_mpi_processes(mpi_comm) == 1)
      return;

    std::map<unsigned int, std::vector<char>> send_data;
    for (const auto &[rank, indices] : ghost_send_indices)
      {
        auto &data = send_data[rank];
        for (const unsigned int k : indices)
          data.push_back(own_flags[k]);
      }
    for (const auto &[rank, data] : dealii::Utilities::MPI::some_to_some(mpi_comm, send_data))
      {
        const auto range = ghost_ranges.find(rank);
        AssertThrow(range != ghost_ranges.end() and
                      range->second.second - range->second.first == data.size(),
                    dealii::ExcMessage("The flags of the ghost points do not match."));
        for (unsigned int i = 0; i < data.size(); ++i)
          ghost_flags[range->second.first + i - n_owned] = data[i];
      }
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::sort_owned_points()
  {
    AssertDimension(points.size(), n_owned);
    std::vector<unsigned int> order(n_owned);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](const unsigned int a, const unsigned int b) {
      return ids[a] < ids[b];
    });
    if (std::is_sorted(order.begin(), order.end()))
      return;

    const auto permute = [&](auto &vector) {
      if (vector.size() != n_owned)
        return;
      auto copy = vector;
      for (unsigned int k = 0; k < n_owned; ++k)
        vector[k] = copy[order[k]];
    };
    permute(points);
    permute(normals);
    permute(ids);
    permute(approach);
    permute(convergence);
    permute(inner_approach);
    permute(inner_convergence);
    permute(crossed);
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::migrate(const dealii::DoFHandler<dim> &dof_handler_band)
  {
    clear_ghosts();
    if (dealii::Utilities::MPI::n_mpi_processes(mpi_comm) == 1)
      return;

    const bool with_rules = approach.size() == n_owned and convergence.size() == n_owned and
                            inner_approach.size() == n_owned and
                            inner_convergence.size() == n_owned and crossed.size() == n_owned;

    // cells of the owned points (locally owned or ghost cells): points in the cells of other
    // processes are sent to their owners; points outside of the locally owned and ghost cells
    // (moved by more than the ghost layer of the mesh) to the processes, whose region contains
    // them
    const auto locations =
      find_cells(dof_handler_band,
                 std::vector<dealii::Point<dim>>(points.begin(), points.begin() + n_owned));
    const auto region_tree = dealii::pack_rtree(remote_regions);
    std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>> regions;

    std::map<unsigned int, std::vector<double>> send_data;
    std::vector<bool>                           is_kept(n_owned, false);
    for (unsigned int k = 0; k < n_owned; ++k)
      {
        std::vector<unsigned int> ranks;
        if (locations[k] and locations[k]->is_locally_owned)
          {
            is_kept[k] = true;
            continue;
          }
        else if (locations[k])
          ranks.push_back(locations[k]->subdomain_id);
        else
          {
            regions.clear();
            region_tree.query(boost::geometry::index::intersects(points[k]),
                              std::back_inserter(regions));
            for (const auto &region : regions)
              ranks.push_back(region.second);
            std::sort(ranks.begin(), ranks.end());
            ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
          }

        for (const unsigned int rank : ranks)
          {
            auto &data = send_data[rank];
            for (unsigned int d = 0; d < dim; ++d)
              data.push_back(points[k][d]);
            for (unsigned int d = 0; d < dim; ++d)
              data.push_back(normals[k][d]);
            for (const unsigned int i : ids[k])
              data.push_back(i);
            if (with_rules)
              {
                data.push_back(approach[k]);
                data.push_back(convergence[k]);
                data.push_back(inner_approach[k]);
                data.push_back(inner_convergence[k]);
                data.push_back(crossed[k] ? 1. : 0.);
              }
          }
      }

    // kept points
    unsigned int n_kept = 0;
    for (unsigned int k = 0; k < n_owned; ++k)
      if (is_kept[k])
        {
          points[n_kept]  = points[k];
          normals[n_kept] = normals[k];
          ids[n_kept]     = ids[k];
          if (with_rules)
            {
              approach[n_kept]          = approach[k];
              convergence[n_kept]       = convergence[k];
              inner_approach[n_kept]    = inner_approach[k];
              inner_convergence[n_kept] = inner_convergence[k];
              crossed[n_kept]           = crossed[k];
            }
          ++n_kept;
        }
    const auto resize = [&](const unsigned int n) {
      points.resize(n);
      normals.resize(n);
      ids.resize(n);
      if (with_rules)
        {
          approach.resize(n);
          convergence.resize(n);
          inner_approach.resize(n);
          inner_convergence.resize(n);
          crossed.resize(n);
        }
    };
    resize(n_kept);

    // received points: kept, if they lie in a locally owned cell of the band
    const unsigned int                  entries = 2 * dim + 3 + (with_rules ? 5 : 0);
    std::vector<dealii::Point<dim>>     received_points;
    std::vector<dealii::Tensor<1, dim>> received_normals;
    std::vector<Id>                     received_ids;
    std::vector<std::array<double, 5>>  received_rules;
    for (const auto &[rank, data] : dealii::Utilities::MPI::some_to_some(mpi_comm, send_data))
      {
        AssertDimension(data.size() % entries, 0);
        for (std::size_t k = 0; k < data.size();)
          {
            dealii::Point<dim>     point;
            dealii::Tensor<1, dim> normal;
            Id                     id;
            for (unsigned int d = 0; d < dim; ++d)
              point[d] = data[k++];
            for (unsigned int d = 0; d < dim; ++d)
              normal[d] = data[k++];
            for (auto &i : id)
              i = static_cast<unsigned int>(data[k++]);
            std::array<double, 5> rules{};
            if (with_rules)
              for (auto &value : rules)
                value = data[k++];
            received_points.push_back(point);
            received_normals.push_back(normal);
            received_ids.push_back(id);
            received_rules.push_back(rules);
          }
      }

    const auto received_locations = find_cells(dof_handler_band, received_points);
    for (unsigned int k = 0; k < received_points.size(); ++k)
      if (received_locations[k] and received_locations[k]->is_locally_owned)
        {
          points.push_back(received_points[k]);
          normals.push_back(received_normals[k]);
          ids.push_back(received_ids[k]);
          if (with_rules)
            {
              approach.push_back(received_rules[k][0]);
              convergence.push_back(received_rules[k][1]);
              inner_approach.push_back(received_rules[k][2]);
              inner_convergence.push_back(received_rules[k][3]);
              crossed.push_back(received_rules[k][4] > 0.5);
            }
        }
    n_owned = points.size();

    sort_owned_points();
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::evaluate_at_points(
    const dealii::DoFHandler<dim>         &dof_handler_band,
    const VectorType                      &level_set_band,
    const std::vector<dealii::Point<dim>> &query_points,
    const std::vector<bool>               &flags,
    std::vector<double>                   &values,
    std::vector<bool>                     &found) const
  {
    AssertDimension(query_points.size(), flags.size());
    values.assign(query_points.size(), 0.);
    found.assign(query_points.size(), false);

    const auto evaluate = [&](const dealii::CellId &cell_id, const dealii::Point<dim> &x) {
      const auto cell =
        dof_handler_band.get_triangulation().create_cell_iterator(cell_id)->as_dof_handler_iterator(
          dof_handler_band);
      const auto              &fe = cell->get_fe();
      const AffineCellMap<dim> map(cell);
      dealii::Vector<number>   cell_values(fe.n_dofs_per_cell());
      cell->get_dof_values(level_set_band, cell_values);
      const dealii::Point<dim> unit_point = map.to_unit(x);
      double                   value      = 0.;
      for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
        value += cell_values[i] * fe.shape_value(i, unit_point);
      return value;
    };

    std::vector<dealii::Point<dim>> flagged_points;
    std::vector<unsigned int>       flagged_indices;
    for (unsigned int k = 0; k < query_points.size(); ++k)
      if (flags[k])
        {
          flagged_points.push_back(query_points[k]);
          flagged_indices.push_back(k);
        }
    const auto locations = find_cells(dof_handler_band, flagged_points);

    // requests to the owners of the ghost cells: index, cell id, point
    std::map<unsigned int, std::vector<double>> requests;
    for (unsigned int i = 0; i < flagged_points.size(); ++i)
      {
        if (not locations[i])
          continue;
        const unsigned int k = flagged_indices[i];
        if (locations[i]->is_locally_owned)
          {
            values[k] = evaluate(locations[i]->cell_id, query_points[k]);
            found[k]  = true;
          }
        else
          {
            auto &data = requests[locations[i]->subdomain_id];
            data.push_back(k);
            // binary representation of the cell id (64-bit integers as two 32-bit halves)
            for (const std::uint64_t c : locations[i]->cell_id.template to_binary<dim>())
              {
                data.push_back(static_cast<double>(c >> 32));
                data.push_back(static_cast<double>(c & 0xffffffffULL));
              }
            for (unsigned int d = 0; d < dim; ++d)
              data.push_back(query_points[k][d]);
          }
      }

    if (dealii::Utilities::MPI::n_mpi_processes(mpi_comm) == 1)
      return;

    std::map<unsigned int, std::vector<double>> answers;
    for (const auto &[rank, data] : dealii::Utilities::MPI::some_to_some(mpi_comm, requests))
      {
        auto &answer = answers[rank];
        for (std::size_t k = 0; k < data.size();)
          {
            const double                index = data[k++];
            dealii::CellId::binary_type binary;
            for (auto &c : binary)
              {
                const auto high = static_cast<std::uint64_t>(data[k++]);
                const auto low  = static_cast<std::uint64_t>(data[k++]);
                c               = (high << 32) | low;
              }
            dealii::Point<dim> x;
            for (unsigned int d = 0; d < dim; ++d)
              x[d] = data[k++];
            answer.push_back(index);
            answer.push_back(evaluate(dealii::CellId(binary), x));
          }
      }
    for (const auto &[rank, data] : dealii::Utilities::MPI::some_to_some(mpi_comm, answers))
      for (std::size_t k = 0; k < data.size(); k += 2)
        {
          const unsigned int index = static_cast<unsigned int>(data[k]);
          values[index]            = data[k + 1];
          found[index]             = true;
        }
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::prepare_for_serialization(
    const dealii::Triangulation<dim> &triangulation)
  {
    restart_points_of_cell.clear();

    std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points;
    for (unsigned int k = 0; k < n_owned; ++k)
      indexed_points.emplace_back(points[k], k);
    const auto point_tree = dealii::pack_rtree(indexed_points);

    // locally owned cell containing each owned point (the cell with the smallest CellId)
    constexpr double                                         tolerance = 1e-10;
    std::vector<std::optional<dealii::CellId>>               cells(n_owned);
    std::vector<std::pair<dealii::Point<dim>, unsigned int>> candidates;
    for (const auto &cell : triangulation.active_cell_iterators())
      {
        if (not cell->is_locally_owned())
          continue;
        const AffineCellMap<dim> map(cell);
        auto                     box = cell->bounding_box();
        box.extend(tolerance * map.cell_size);
        candidates.clear();
        point_tree.query(boost::geometry::index::intersects(box), std::back_inserter(candidates));
        for (const auto &[point, k] : candidates)
          {
            const dealii::Point<dim> unit_point = map.to_unit(point);
            bool                     is_inside  = true;
            for (unsigned int d = 0; d < dim; ++d)
              is_inside =
                is_inside and unit_point[d] >= -tolerance and unit_point[d] <= 1. + tolerance;
            if (is_inside and (not cells[k] or cell->id() < *cells[k]))
              cells[k] = cell->id();
          }
      }
    for (unsigned int k = 0; k < n_owned; ++k)
      if (cells[k])
        restart_points_of_cell[*cells[k]].push_back(k);
  }

  template <int dim, typename number>
  std::vector<double>
  NarrowBandInterfacePoints<dim, number>::get_restart_data(
    const typename dealii::Triangulation<dim>::cell_iterator &cell) const
  {
    std::vector<double> data;
    const auto          entry = restart_points_of_cell.find(cell->id());
    if (entry == restart_points_of_cell.end())
      return data;
    for (const unsigned int k : entry->second)
      {
        for (unsigned int d = 0; d < dim; ++d)
          data.push_back(points[k][d]);
        for (unsigned int d = 0; d < dim; ++d)
          data.push_back(normals[k][d]);
        for (const unsigned int i : ids[k])
          data.push_back(i);
      }
    return data;
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::add_restart_data(const std::vector<double> &data)
  {
    AssertDimension(points.size(), n_owned);
    AssertDimension(data.size() % (2 * dim + 3), 0);
    for (std::size_t k = 0; k < data.size();)
      {
        dealii::Point<dim>     point;
        dealii::Tensor<1, dim> normal;
        Id                     id;
        for (unsigned int d = 0; d < dim; ++d)
          point[d] = data[k++];
        for (unsigned int d = 0; d < dim; ++d)
          normal[d] = data[k++];
        for (auto &i : id)
          i = static_cast<unsigned int>(data[k++]);
        points.push_back(point);
        normals.push_back(normal);
        ids.push_back(id);
      }
    n_owned = points.size();
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::finish_restart()
  {
    approach.clear();
    convergence.clear();
    inner_approach.clear();
    inner_convergence.clear();
    crossed.clear();
    points_of_cell.clear();
    is_unresolved.clear();
    located = false;
    sort_owned_points();
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::pack_gap_points(
    const dealii::DoFHandler<dim> &dof_handler,
    const VectorType              &level_set,
    const unsigned int             n_points_1d,
    std::vector<double>           &data,
    const std::vector<bool>       *excluded_cells,
    unsigned int                  *n_excluded_points,
    const bool                     trusted,
    const std::vector<double>     *additional_points) const
  {
    // Note: the quadrature generator keeps a pointer to the quadrature collection.
    const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(n_points_1d)};
    dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                               dof_handler,
                                                                               level_set);

    // points and additional points (e.g., interpolated points, which are not yet appended; their
    // index is points.size(), i.e., they are only used for the gap test)
    std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points;
    indexed_points.reserve(points.size());
    for (unsigned int k = 0; k < points.size(); ++k)
      indexed_points.emplace_back(points[k], k);
    if (additional_points != nullptr)
      for (std::size_t k = 0; k < additional_points->size(); k += 2 * dim)
        {
          dealii::Point<dim> x;
          for (unsigned int d = 0; d < dim; ++d)
            x[d] = (*additional_points)[k + d];
          indexed_points.emplace_back(x, points.size());
        }
    const auto point_tree = dealii::pack_rtree(indexed_points);

    std::vector<std::pair<dealii::Point<dim>, unsigned int>> nearest, neighbors;
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        const unsigned int index        = cell->active_cell_index();
        const double       h            = cell->minimum_vertex_distance();
        const double       min_distance = h / n_points_1d;
        bool               excluded     = excluded_cells != nullptr and (*excluded_cells)[index];

        // trusted insertion: no points in cut cells without usable points
        if (trusted and not excluded)
          {
            const bool has_usable_point =
              index < points_of_cell.size() and std::any_of(points_of_cell[index].begin(),
                                                            points_of_cell[index].end(),
                                                            [&](const unsigned int k) {
                                                              return k >= is_unresolved.size() or
                                                                     not is_unresolved[k];
                                                            });
            excluded = not has_usable_point;
          }

        std::vector<double> cell_data;
        pack_surface_points(
          cell, quadrature_generator, cell_data, [&](const dealii::Point<dim> &x) {
            nearest.clear();
            point_tree.query(boost::geometry::index::nearest(x, 1), std::back_inserter(nearest));
            return nearest.empty() or nearest[0].first.distance(x) > min_distance;
          });

        for (std::size_t k = 0; k < cell_data.size(); k += 2 * dim)
          {
            bool accept = not excluded;

            // trusted insertion: no point, which would be unresolved itself
            if (accept and trusted)
              {
                dealii::Point<dim>     x;
                dealii::Tensor<1, dim> n;
                for (unsigned int d = 0; d < dim; ++d)
                  {
                    x[d] = cell_data[k + d];
                    n[d] = cell_data[k + dim + d];
                  }
                const double       distance = unresolved_distance * h;
                dealii::Point<dim> lower = x, upper = x;
                for (unsigned int d = 0; d < dim; ++d)
                  {
                    lower[d] -= distance;
                    upper[d] += distance;
                  }
                neighbors.clear();
                point_tree.query(boost::geometry::index::intersects(
                                   dealii::BoundingBox<dim>(std::make_pair(lower, upper))),
                                 std::back_inserter(neighbors));
                for (const auto &[point, j] : neighbors)
                  if (j < normals.size() and point.distance(x) < distance and normals[j] * n < 0.)
                    {
                      accept = false;
                      break;
                    }
              }

            if (accept)
              data.insert(data.end(), cell_data.begin() + k, cell_data.begin() + k + 2 * dim);
            else if (n_excluded_points != nullptr)
              ++(*n_excluded_points);
          }
      }
  }

  template <int dim, typename number>
  unsigned int
  NarrowBandInterfacePoints<dim, number>::pack_interpolated_gap_points(
    const dealii::DoFHandler<dim> &dof_handler,
    const VectorType              &level_set,
    const unsigned int             n_points_1d,
    const double                   search_distance,
    std::vector<double>           &data,
    const double                   max_angle,
    const bool                     fit,
    unsigned int                  *n_open_gap_points) const
  {
    AssertThrow(max_angle > 0. and max_angle < 90.,
                dealii::ExcMessage("The maximum angle must be between 0 and 90 degrees."));
    // angle of 60 degrees: exactly 1/2 (no rounding of the cosine)
    const double min_cosine =
      max_angle == 60. ? 0.5 : std::cos(max_angle * dealii::numbers::PI / 180.);

    std::vector<dealii::Point<dim>>     candidates;
    std::vector<dealii::Tensor<1, dim>> candidate_normals;
    std::vector<double>                 candidate_sizes;

    if (dim == 3 or (dim == 2 and fit))
      {
        // Local fit (2D and 3D): the candidates are the quadrature points of the zero level set,
        // which are farther than h / n from all points (the gaps of pack_gap_points()); only
        // their tangential position is taken from the level set. The position along the normal
        // vector and the normal vector are taken from a quadratic height function over the
        // tangent plane, which is fitted to the positions and normal vectors of the neighboring
        // points (least squares). A candidate is only used, if it is enclosed by neighboring
        // points (interpolation, no extrapolation beyond the edge of a point set).
        std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points;
        indexed_points.reserve(points.size());
        for (unsigned int k = 0; k < points.size(); ++k)
          indexed_points.emplace_back(points[k], k);
        const auto point_tree = dealii::pack_rtree(indexed_points);

        const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(n_points_1d)};
        dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                                   dof_handler,
                                                                                   level_set);

        // number of angular sectors of the tangent plane (nearest neighbor per sector), number of
        // additional nearest neighbors and number of coefficients of the quadratic height function
        constexpr unsigned int n_sectors = dim == 2 ? 2 : 8;
        // neighbors within 60 degrees of the tangent plane (as in 2D)
        const double max_normal_fraction = std::sqrt(3.) / 2.;
        // largest difference of the heights of the Hermite curves relative to the cell size
        constexpr double max_residual = 0.02;

        std::vector<std::pair<dealii::Point<dim>, unsigned int>> nearest, neighbors;
        std::vector<std::pair<double, unsigned int>>             candidates_by_distance;
        unsigned int                                             n_open = 0;
        for (const auto &cell : dof_handler.active_cell_iterators())
          {
            if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
              continue;

            const double h      = cell->minimum_vertex_distance();
            const double radius = search_distance * h;
            const double gap    = h / n_points_1d;

            std::vector<double> cell_data;
            pack_surface_points(cell,
                                quadrature_generator,
                                cell_data,
                                [&](const dealii::Point<dim> &x) {
                                  nearest.clear();
                                  point_tree.query(boost::geometry::index::nearest(x, 1),
                                                   std::back_inserter(nearest));
                                  return not nearest.empty() and nearest[0].first.distance(x) > gap;
                                });

            for (std::size_t k = 0; k < cell_data.size(); k += 2 * dim)
              {
                dealii::Point<dim>     x0;
                dealii::Tensor<1, dim> normal_level_set;
                for (unsigned int d = 0; d < dim; ++d)
                  {
                    x0[d]               = cell_data[k + d];
                    normal_level_set[d] = cell_data[k + dim + d];
                  }

                // neighbors within the search radius, sorted by distance
                dealii::Point<dim> lower = x0, upper = x0;
                for (unsigned int d = 0; d < dim; ++d)
                  {
                    lower[d] -= radius;
                    upper[d] += radius;
                  }
                neighbors.clear();
                point_tree.query(boost::geometry::index::intersects(
                                   dealii::BoundingBox<dim>(std::make_pair(lower, upper))),
                                 std::back_inserter(neighbors));
                candidates_by_distance.clear();
                for (const auto &[point, j] : neighbors)
                  if (const double distance = point.distance(x0); distance < radius)
                    candidates_by_distance.emplace_back(distance, j);
                std::sort(candidates_by_distance.begin(), candidates_by_distance.end());

                // Neighbors in the frame with the normal vector nf: the points with the
                // orientation of the level set within 60 degrees of the tangent plane (and, if
                // min_cos > -1, n_j . nf > min_cos), the nearest one per angular sector of the
                // tangent plane and the nearest ones. Returns true, if the candidate is enclosed
                // by the sector neighbors (2D: neighbors on both sides; 3D: largest angle between
                // the directions of two consecutive sector neighbors below 180 degrees).
                std::array<dealii::Tensor<1, dim>, (dim > 1 ? dim - 1 : 1)> t;
                std::array<unsigned int, n_sectors>                         sector_neighbor;
                std::vector<unsigned int>                                   selected;
                const auto select_neighbors = [&](const dealii::Tensor<1, dim> &nf,
                                                  const double                  min_cos) {
                  if constexpr (dim == 2)
                    t[0] = dealii::Tensor<1, dim>({-nf[1], nf[0]});
                  else if constexpr (dim == 3)
                    {
                      dealii::Tensor<1, dim> e;
                      e[std::abs(nf[0]) < 0.9 ? 0 : 1] = 1.;
                      t[0]                             = e - (e * nf) * nf;
                      t[0] /= t[0].norm();
                      t[1] = dealii::cross_product_3d(nf, t[0]);
                    }
                  sector_neighbor.fill(dealii::numbers::invalid_unsigned_int);
                  selected.clear();
                  for (const auto &[distance, j] : candidates_by_distance)
                    {
                      if (normals[j] * normal_level_set <= 0. or normals[j] * nf <= min_cos)
                        continue;
                      const dealii::Tensor<1, dim> v = points[j] - x0;
                      if (std::abs(v * nf) >= max_normal_fraction * distance)
                        continue;
                      unsigned int sector = 0;
                      if constexpr (dim == 2)
                        sector = v * t[0] > 0. ? 1 : 0;
                      else if constexpr (dim == 3)
                        {
                          const double angle = std::atan2(v * t[1], v * t[0]) + dealii::numbers::PI;
                          sector             = std::min(n_sectors - 1,
                                            static_cast<unsigned int>(
                                              angle / (2. * dealii::numbers::PI) * n_sectors));
                        }
                      const bool new_sector =
                        sector_neighbor[sector] == dealii::numbers::invalid_unsigned_int;
                      if (new_sector)
                        {
                          sector_neighbor[sector] = j;
                          selected.push_back(j);
                        }
                    }

                  std::vector<double> angles;
                  for (const unsigned int j : sector_neighbor)
                    if (j != dealii::numbers::invalid_unsigned_int)
                      {
                        const dealii::Tensor<1, dim> v = points[j] - x0;
                        if constexpr (dim == 2)
                          angles.push_back(v * t[0] > 0. ? 0. : dealii::numbers::PI);
                        else if constexpr (dim == 3)
                          angles.push_back(std::atan2(v * t[1], v * t[0]));
                      }
                  if constexpr (dim == 2)
                    return angles.size() == 2;
                  if (angles.size() < 3)
                    return false;
                  std::sort(angles.begin(), angles.end());
                  double max_gap = angles.front() + 2. * dealii::numbers::PI - angles.back();
                  for (unsigned int i = 1; i < angles.size(); ++i)
                    max_gap = std::max(max_gap, angles[i] - angles[i - 1]);
                  return max_gap < dealii::numbers::PI;
                };

                // (1) frame of the level set normal; (2) frame of the mean normal vector n0 of the
                // sector neighbors (centered in the gap), neighbors within max_angle of n0, and
                // the angle between two sector neighbors below max_angle (as for the two points
                // of a gap of the Hermite interpolation)
                bool                   enclosed = select_neighbors(normal_level_set, -1.);
                dealii::Tensor<1, dim> n0;
                if (enclosed)
                  {
                    for (const unsigned int j : sector_neighbor)
                      if (j != dealii::numbers::invalid_unsigned_int)
                        n0 += normals[j];
                    enclosed = n0.norm() > 0.;
                  }
                if (enclosed)
                  {
                    n0 /= n0.norm();
                    enclosed = select_neighbors(n0, min_cosine);
                  }
                if (enclosed)
                  for (const unsigned int i : sector_neighbor)
                    for (const unsigned int j : sector_neighbor)
                      if (i != dealii::numbers::invalid_unsigned_int and
                          j != dealii::numbers::invalid_unsigned_int and
                          normals[i] * normals[j] <= min_cosine)
                        enclosed = false;
                if (not enclosed)
                  {
                    ++n_open;
                    continue;
                  }

                // Hermite interpolation across the gap: for each pair (i, j) of sector neighbors
                // on opposite sides of the candidate (angle between their directions in the
                // tangent plane above 120 degrees; 2D: the two neighbors), the cubic Hermite curve
                // between x_i and x_j with the tangents L tau_i and L tau_j (projections of the
                // chord onto the tangent planes of the points, |x_j - x_i| = L) is evaluated at
                // the parameter, at which it passes closest to the candidate in the tangent plane
                // of n0. The new point is the candidate moved along n0 to the weighted mean height
                // of these curve points (weights 1 / (d + h / 10)^2 with the tangential distance
                // d of the curve point from the candidate; 2D: d = 0), its normal vector the
                // weighted mean of the normal vectors of the curves (normal vectors of the points
                // interpolated linearly and orthogonalized to the curve). The candidate is
                // rejected, if the heights differ by more than max_residual h.
                const auto tangential = [&](const dealii::Tensor<1, dim> &v) {
                  return v - (v * n0) * n0;
                };
                double                 sum_weights = 0., sum_heights = 0.;
                dealii::Tensor<1, dim> sum_normals;
                double                 min_height = std::numeric_limits<double>::max();
                double                 max_height = std::numeric_limits<double>::lowest();
                for (unsigned int a = 0; a < n_sectors; ++a)
                  for (unsigned int b = a + 1; b < n_sectors; ++b)
                    {
                      const unsigned int i = sector_neighbor[a], j = sector_neighbor[b];
                      if (i == dealii::numbers::invalid_unsigned_int or
                          j == dealii::numbers::invalid_unsigned_int)
                        continue;
                      const dealii::Tensor<1, dim> di = tangential(points[i] - x0),
                                                   dj = tangential(points[j] - x0);
                      if (di * dj > -0.5 * di.norm() * dj.norm())
                        continue;

                      const dealii::Tensor<1, dim> chord = points[j] - points[i];
                      const double                 L     = chord.norm();
                      dealii::Tensor<1, dim> tau_i = chord - (chord * normals[i]) * normals[i];
                      dealii::Tensor<1, dim> tau_j = chord - (chord * normals[j]) * normals[j];
                      if (tau_i.norm() == 0. or tau_j.norm() == 0.)
                        continue;
                      const dealii::Tensor<1, dim> m_i   = L / tau_i.norm() * tau_i;
                      const dealii::Tensor<1, dim> m_j   = L / tau_j.norm() * tau_j;
                      const auto                   curve = [&](const double s) {
                        const double s2 = s * s, s3 = s2 * s;
                        return points[i] * (2. * s3 - 3. * s2 + 1.) + m_i * (s3 - 2. * s2 + s) +
                               points[j] * (-2. * s3 + 3. * s2) + m_j * (s3 - s2);
                      };
                      const auto derivative = [&](const double s) {
                        const double s2 = s * s;
                        return points[i] * (6. * s2 - 6. * s) + m_i * (3. * s2 - 4. * s + 1.) +
                               points[j] * (-6. * s2 + 6. * s) + m_j * (3. * s2 - 2. * s);
                      };

                      // parameter of the smallest tangential distance to the candidate: sampling
                      // and Newton's method for (d/ds) |P (c(s) - x0)|^2 / 2 = 0
                      double s = 0.5, best = std::numeric_limits<double>::max();
                      for (unsigned int q = 1; q < 32; ++q)
                        if (const double d = tangential(curve(q / 32.) - x0).norm_square();
                            d < best)
                          {
                            best = d;
                            s    = q / 32.;
                          }
                      for (unsigned int it = 0; it < 8; ++it)
                        {
                          const dealii::Tensor<1, dim> r  = tangential(curve(s) - x0);
                          const dealii::Tensor<1, dim> dc = tangential(derivative(s));
                          if (dc.norm_square() == 0.)
                            break;
                          s = std::clamp(s - (r * dc) / dc.norm_square(), 0., 1.);
                        }
                      const dealii::Point<dim>     c        = curve(s);
                      const double                 distance = tangential(c - x0).norm();
                      const double                 height   = (c - x0) * n0;
                      const dealii::Tensor<1, dim> tangent  = derivative(s) / derivative(s).norm();
                      dealii::Tensor<1, dim>       normal = (1. - s) * normals[i] + s * normals[j];
                      normal -= (normal * tangent) * tangent;
                      if (normal.norm() == 0.)
                        continue;
                      normal /= normal.norm();

                      const double weight =
                        1. / dealii::Utilities::fixed_power<2>(distance / h + 0.1);
                      sum_weights += weight;
                      sum_heights += weight * height;
                      sum_normals += weight * normal;
                      min_height = std::min(min_height, height);
                      max_height = std::max(max_height, height);
                    }
                if (sum_weights == 0. or max_height - min_height > max_residual * h or
                    sum_normals.norm() == 0.)
                  {
                    ++n_open;
                    continue;
                  }

                const dealii::Point<dim> x = x0 + (sum_heights / sum_weights) * n0;
                dealii::Tensor<1, dim>   n = sum_normals / sum_normals.norm();
                candidates.push_back(x);
                candidate_normals.push_back(n);
                candidate_sizes.push_back(h);
              }
          }
        if (n_open_gap_points != nullptr)
          *n_open_gap_points = n_open;
      }
    else if constexpr (dim == 2)
      {
        std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points;
        indexed_points.reserve(points.size());
        for (unsigned int k = 0; k < points.size(); ++k)
          indexed_points.emplace_back(points[k], k);
        const auto point_tree = dealii::pack_rtree(indexed_points);

        const auto tangent = [&](const unsigned int k) {
          return dealii::Tensor<1, dim>({-normals[k][1], normals[k][0]});
        };

        // nearest neighbor of the point k in the direction sign * tau_k (or invalid)
        std::vector<std::pair<dealii::Point<dim>, unsigned int>> neighbors;
        const auto neighbor = [&](const unsigned int k, const double sign, const double radius) {
          dealii::Point<dim> lower = points[k], upper = points[k];
          for (unsigned int d = 0; d < dim; ++d)
            {
              lower[d] -= radius;
              upper[d] += radius;
            }
          neighbors.clear();
          point_tree.query(boost::geometry::index::intersects(
                             dealii::BoundingBox<dim>(std::make_pair(lower, upper))),
                           std::back_inserter(neighbors));
          unsigned int best          = dealii::numbers::invalid_unsigned_int;
          double       best_distance = radius;
          for (const auto &[point, j] : neighbors)
            {
              if (j == k or normals[j] * normals[k] <= min_cosine)
                continue;
              const dealii::Tensor<1, dim> v        = point - points[k];
              const double                 distance = v.norm();
              if (distance < best_distance and sign * (tangent(k) * v) > 0.5 * distance)
                {
                  best          = j;
                  best_distance = distance;
                }
            }
          return best;
        };

        for (const auto &cell : dof_handler.get_triangulation().active_cell_iterators())
          {
            if (not cell->is_locally_owned() or cell->active_cell_index() >= points_of_cell.size())
              continue;

            const double h      = cell->minimum_vertex_distance();
            const double radius = search_distance * h;
            for (const unsigned int i : points_of_cell[cell->active_cell_index()])
              {
                const unsigned int j = neighbor(i, 1., radius);
                if (j == dealii::numbers::invalid_unsigned_int)
                  continue;
                const double L = points[i].distance(points[j]);
                // gap: the midpoint is farther than h / n from both points (the same criterion as
                // the gap points of the zero level set, see pack_gap_points())
                if (L <= 2. * h / n_points_1d or neighbor(j, -1., radius) != i)
                  continue;

                // cubic Hermite curve between x_i and x_j with the tangents L tau_i and L tau_j
                const unsigned int n_new =
                  static_cast<unsigned int>(std::ceil(L * n_points_1d / h - 1e-10)) - 1;
                const dealii::Tensor<1, dim> m_i = L * tangent(i), m_j = L * tangent(j);
                for (unsigned int q = 1; q <= n_new; ++q)
                  {
                    const double             s  = static_cast<double>(q) / (n_new + 1);
                    const double             s2 = s * s, s3 = s2 * s;
                    const dealii::Point<dim> x = points[i] * (2. * s3 - 3. * s2 + 1.) +
                                                 m_i * (s3 - 2. * s2 + s) +
                                                 points[j] * (-2. * s3 + 3. * s2) + m_j * (s3 - s2);
                    const dealii::Tensor<1, dim> dx =
                      points[i] * (6. * s2 - 6. * s) + m_i * (3. * s2 - 4. * s + 1.) +
                      points[j] * (-6. * s2 + 6. * s) + m_j * (3. * s2 - 2. * s);
                    dealii::Tensor<1, dim> n({dx[1], -dx[0]});
                    n /= n.norm();
                    if (n * normals[i] < 0.)
                      n = -n;
                    candidates.push_back(x);
                    candidate_normals.push_back(n);
                    candidate_sizes.push_back(h);
                  }
              }
          }
      }

    // support check: |phi| <= c_s h at the point and phi increases along the normal vector
    // (values at x - delta n, x, x + delta n with delta = h / 4; collective)
    std::vector<dealii::Point<dim>> query_points;
    for (unsigned int k = 0; k < candidates.size(); ++k)
      {
        const double delta = 0.25 * candidate_sizes[k];
        query_points.push_back(candidates[k] - delta * candidate_normals[k]);
        query_points.push_back(candidates[k]);
        query_points.push_back(candidates[k] + delta * candidate_normals[k]);
      }
    std::vector<double> values;
    std::vector<bool>   found;
    evaluate_at_points(dof_handler,
                       level_set,
                       query_points,
                       std::vector<bool>(query_points.size(), true),
                       values,
                       found);

    unsigned int n_rejected = 0;
    for (unsigned int k = 0; k < candidates.size(); ++k)
      {
        // orientation from the probes found in cells with DoFs (a probe may lie in a cell, which
        // is not cut)
        const double value       = values[3 * k + 1];
        const bool   found_minus = found[3 * k], found_plus = found[3 * k + 2];
        const bool   increasing = (found_minus and found_plus) ? values[3 * k + 2] > values[3 * k] :
                                  found_plus                   ? values[3 * k + 2] > value :
                                  found_minus                  ? value > values[3 * k] :
                                                                 false;
        const bool   supported  = found[3 * k + 1] and
                               std::abs(value) <= support_tolerance * candidate_sizes[k] and
                               increasing;
        if (not supported)
          {
            ++n_rejected;
            continue;
          }
        for (unsigned int d = 0; d < dim; ++d)
          data.push_back(candidates[k][d]);
        for (unsigned int d = 0; d < dim; ++d)
          data.push_back(candidate_normals[k][d]);
      }
    return n_rejected;
  }

  template <int dim, typename number>
  std::vector<bool>
  NarrowBandInterfacePoints<dim, number>::find_cells_near_unresolved_points(
    const dealii::DoFHandler<dim> &dof_handler,
    const double                   buffer) const
  {
    std::vector<bool> result(dof_handler.get_triangulation().n_active_cells(), false);

    std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points;
    indexed_points.reserve(points.size());
    for (unsigned int k = 0; k < points.size(); ++k)
      indexed_points.emplace_back(points[k], k);
    const auto point_tree = dealii::pack_rtree(indexed_points);

    // unresolved points, evaluated on demand with the cell size of the querying cell (-1: unknown)
    std::vector<signed char>                                 unresolved(points.size(), -1);
    std::vector<std::pair<dealii::Point<dim>, unsigned int>> candidates, neighbors;
    const auto is_unresolved_point = [&](const unsigned int k, const double h) {
      if (unresolved[k] < 0)
        {
          const double       distance = unresolved_distance * h;
          dealii::Point<dim> lower = points[k], upper = points[k];
          for (unsigned int d = 0; d < dim; ++d)
            {
              lower[d] -= distance;
              upper[d] += distance;
            }
          neighbors.clear();
          point_tree.query(boost::geometry::index::intersects(
                             dealii::BoundingBox<dim>(std::make_pair(lower, upper))),
                           std::back_inserter(neighbors));
          unresolved[k] = 0;
          for (const auto &[point, j] : neighbors)
            if (point.distance(points[k]) < distance and normals[j] * normals[k] < 0.)
              {
                unresolved[k] = 1;
                break;
              }
        }
      return unresolved[k] == 1;
    };

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        const double h   = cell->minimum_vertex_distance();
        auto         box = cell->bounding_box();
        box.extend(buffer * h);
        candidates.clear();
        point_tree.query(boost::geometry::index::intersects(box), std::back_inserter(candidates));
        for (const auto &[point, k] : candidates)
          if (is_unresolved_point(k, h))
            {
              result[cell->active_cell_index()] = true;
              break;
            }
      }
    return result;
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::seed(const dealii::DoFHandler<dim> &dof_handler,
                                               const VectorType              &level_set,
                                               const unsigned int             n_points_1d)
  {
    // quadrature points of the zero level set of the locally owned cells
    std::vector<double> local_data;
    {
      const bool update_ghosts = not level_set.has_ghost_elements();
      if (update_ghosts)
        level_set.update_ghost_values();

      // Note: the quadrature generator keeps a pointer to the quadrature collection.
      const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(n_points_1d)};
      dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                                 dof_handler,
                                                                                 level_set);

      for (const auto &cell : dof_handler.active_cell_iterators())
        if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
          pack_surface_points(cell, quadrature_generator, local_data);

      if (update_ghosts)
        level_set.zero_out_ghost_values();
    }

    // owned points of the first generation
    mpi_comm = dof_handler.get_mpi_communicator();
    points.clear();
    normals.clear();
    ids.clear();
    n_owned = 0;
    ghost_send_indices.clear();
    ghost_ranges.clear();
    generation = 0;
    append_points(local_data);
    points_per_direction = n_points_1d;

    // length scale for the finite differences of the velocity: minimum cell size
    double min_cell_size = std::numeric_limits<double>::max();
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        min_cell_size = std::min(min_cell_size, cell->minimum_vertex_distance());
    length_scale = dealii::Utilities::MPI::min(min_cell_size, dof_handler.get_mpi_communicator());

    approach.clear();
    convergence.clear();
    inner_approach.clear();
    inner_convergence.clear();
    crossed.clear();
    points_of_cell.clear();
    is_unresolved.clear();
    located = false;
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::advect(dealii::Function<dim> &velocity,
                                                 const number           time,
                                                 const number           time_step)
  {
    AssertThrow(velocity.n_components == dim,
                dealii::ExcMessage("The velocity function needs dim components."));

    // forward integration of the characteristic dx/dt = u(x, t) and of the normal vector from
    // t^n to t^{n+1} with the classical fourth-order Runge-Kutta method: Nanson's formula
    // dm/dt = (div u) m - (grad u)^T m for the area-weighted normal vector m of a material
    // surface element, starting from m = n at t^n; only the direction n = m / |m| is kept. The
    // velocity gradient is approximated by central differences.
    const number old_time = velocity.get_time();
    const number delta    = 1e-4 * length_scale;

    using StateType = std::pair<dealii::Tensor<1, dim>, dealii::Tensor<1, dim>>;
    const auto rhs  = [&](const dealii::Point<dim>     &x,
                         const dealii::Tensor<1, dim> &m,
                         const number                  t) {
      velocity.set_time(t);
      dealii::Tensor<1, dim> u;
      for (unsigned int d = 0; d < dim; ++d)
        u[d] = velocity.value(x, d);

      // grad_u[i][j] = du_i / dx_j
      dealii::Tensor<2, dim> grad_u;
      for (unsigned int j = 0; j < dim; ++j)
        {
          dealii::Point<dim> x_plus = x, x_minus = x;
          x_plus[j] += delta;
          x_minus[j] -= delta;
          for (unsigned int i = 0; i < dim; ++i)
            grad_u[i][j] = (velocity.value(x_plus, i) - velocity.value(x_minus, i)) / (2. * delta);
        }

      return StateType{u, dealii::trace(grad_u) * m - dealii::transpose(grad_u) * m};
    };

    // owned points only (the ghost points are exchanged again after the handover in locate())
    approach.clear();
    inner_approach.clear();
    clear_ghosts();
    const number                          h          = time_step;
    const std::vector<dealii::Point<dim>> old_points = points;
    for (unsigned int k = 0; k < n_owned; ++k)
      {
        const dealii::Point<dim>     x = points[k];
        const dealii::Tensor<1, dim> m = normals[k];

        const auto k1 = rhs(x, m, time);
        const auto k2 = rhs(x + 0.5 * h * k1.first, m + 0.5 * h * k1.second, time + 0.5 * h);
        const auto k3 = rhs(x + 0.5 * h * k2.first, m + 0.5 * h * k2.second, time + 0.5 * h);
        const auto k4 = rhs(x + h * k3.first, m + h * k3.second, time + h);

        points[k] = x + (h / 6.) * (k1.first + 2. * k2.first + 2. * k3.first + k4.first);
        const dealii::Tensor<1, dim> m_new =
          m + (h / 6.) * (k1.second + 2. * k2.second + 2. * k3.second + k4.second);
        const number norm = m_new.norm();
        if (norm > 0.)
          normals[k] = m_new / norm;
      }

    // approach of the flow on the outer side of each point within one time step (merge rule):
    // dt max(0, (u(x - l n) - u(x)) . n) at t^{n+1} with the length scale l, i.e., the
    // displacement, by which a part of the interface on the outer side approaches the point
    // within one time step (nonzero for converging flows, zero for rigid-body motions),
    // and the convergence ratio of this normal velocity difference and the magnitude of the
    // velocity difference (the cosine of the angle between the relative velocity of the flow on
    // this side and the direction towards the point); the same on the inner side (break-up
    // rule: the phase between two parts of the interface is squeezed)
    approach.assign(n_owned, 0.);
    convergence.assign(n_owned, 0.);
    inner_approach.assign(n_owned, 0.);
    inner_convergence.assign(n_owned, 0.);
    crossed.assign(n_owned, false);
    if (merge_distance > 0.)
      {
        // points, which have crossed a line of converging characteristics within the time step:
        // the velocity along the path of a point changes by Delta = u(x^n, t^n) -
        // u(x^{n+1}, t^{n+1}), and the velocity field already changes by more than |Delta| / 2
        // within the distance dt |Delta| from the new position in the direction -Delta, i.e., the
        // point has passed a jump of the velocity, which pushes it back (e.g., the points of the
        // two sides of a tip, which are squeezed together tangentially, cf. the pair test for the
        // normal collisions). For a Lipschitz-continuous velocity with dt |grad u| < 1/2, the
        // velocity changes by less than |Delta| / 2 over this distance, i.e., the test never
        // applies. The test only uses differences of velocities and is invariant under a
        // superposed uniform translation (in contrast to the condition u(x^n) . u(x^{n+1}) < 0).
        std::vector<dealii::Tensor<1, dim>> u_old(n_owned);
        velocity.set_time(time);
        for (unsigned int k = 0; k < n_owned; ++k)
          for (unsigned int d = 0; d < dim; ++d)
            u_old[k][d] = velocity.value(old_points[k], d);

        velocity.set_time(time + h);
        for (unsigned int k = 0; k < n_owned; ++k)
          {
            dealii::Tensor<1, dim> u_new;
            for (unsigned int d = 0; d < dim; ++d)
              u_new[d] = velocity.value(points[k], d);
            const dealii::Tensor<1, dim> change = u_old[k] - u_new;
            const double                 jump   = change.norm();
            if (not(jump > 1e-12 * std::max(u_old[k].norm(), u_new.norm())))
              continue;

            const dealii::Point<dim> probe = points[k] - h * change;
            dealii::Tensor<1, dim>   u_probe;
            for (unsigned int d = 0; d < dim; ++d)
              u_probe[d] = velocity.value(probe, d);
            crossed[k] = (u_probe - u_new).norm() > 0.5 * jump;
          }

        velocity.set_time(time + h);
        for (unsigned int k = 0; k < n_owned; ++k)
          {
            const dealii::Point<dim> outer = points[k] - length_scale * normals[k];
            const dealii::Point<dim> inner = points[k] + length_scale * normals[k];
            dealii::Tensor<1, dim>   u_point, u_outer, u_inner;
            for (unsigned int d = 0; d < dim; ++d)
              {
                u_point[d] = velocity.value(points[k], d);
                u_outer[d] = velocity.value(outer, d);
                u_inner[d] = velocity.value(inner, d);
              }
            // the convergence ratio relates the normal velocity difference to the magnitude of
            // the velocity difference (not to the speed), so that it is invariant under a
            // superposed uniform translation; relative velocities below the round-off level of
            // the speed (e.g., a uniform translation) count as zero
            const auto ratio =
              [](const double rate, const dealii::Tensor<1, dim> &difference, const double speed) {
                const double magnitude = difference.norm();
                return magnitude > 1e-12 * speed ? std::max(0., rate) / magnitude : 0.;
              };

            const double rate = (u_outer - u_point) * normals[k];
            approach[k]       = h * std::max(0., rate);
            convergence[k] =
              ratio(rate, u_outer - u_point, std::max(u_point.norm(), u_outer.norm()));

            const double inner_rate = (u_point - u_inner) * normals[k];
            inner_approach[k]       = h * std::max(0., inner_rate);
            inner_convergence[k] =
              ratio(inner_rate, u_point - u_inner, std::max(u_point.norm(), u_inner.norm()));
          }
      }

    velocity.set_time(old_time);

    points_of_cell.clear();
    is_unresolved.clear();
    located = false;
  }

  template <int dim, typename number>
  std::vector<std::optional<typename NarrowBandInterfacePoints<dim, number>::Location>>
  NarrowBandInterfacePoints<dim, number>::find_cells(
    const dealii::DoFHandler<dim>         &dof_handler_band,
    const std::vector<dealii::Point<dim>> &query_points)
  {
    // cell of the band containing each point (locally owned and ghost cells): on the common
    // boundary of several cells, the cell with the smallest CellId (unique on all processes)
    std::vector<std::optional<Location>> locations(query_points.size());

    std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points;
    indexed_points.reserve(query_points.size());
    for (unsigned int k = 0; k < query_points.size(); ++k)
      indexed_points.emplace_back(query_points[k], k);
    const auto point_tree = dealii::pack_rtree(indexed_points);

    constexpr double tolerance = 1e-10;

    std::vector<std::pair<dealii::Point<dim>, unsigned int>> candidates;
    for (const auto &cell : dof_handler_band.active_cell_iterators())
      {
        if (cell->is_artificial() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        const AffineCellMap<dim> map(cell);

        auto box = cell->bounding_box();
        box.extend(tolerance * map.cell_size);

        candidates.clear();
        point_tree.query(boost::geometry::index::intersects(box), std::back_inserter(candidates));

        for (const auto &[point, k] : candidates)
          {
            const dealii::Point<dim> unit_point = map.to_unit(point);
            bool                     is_inside  = true;
            for (unsigned int d = 0; d < dim; ++d)
              is_inside =
                is_inside and unit_point[d] >= -tolerance and unit_point[d] <= 1. + tolerance;
            if (not is_inside)
              continue;

            const dealii::CellId cell_id = cell->id();
            if (not locations[k] or cell_id < locations[k]->cell_id)
              locations[k] = Location{cell_id,
                                      cell->active_cell_index(),
                                      cell->is_locally_owned(),
                                      cell->subdomain_id()};
          }
      }

    return locations;
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::assign_points_to_cells(
    const dealii::DoFHandler<dim> &dof_handler_band)
  {
    const auto locations =
      find_cells(dof_handler_band,
                 std::vector<dealii::Point<dim>>(points.begin(), points.begin() + n_owned));

    points_of_cell.assign(dof_handler_band.get_triangulation().n_active_cells(), {});
    for (unsigned int k = 0; k < n_owned; ++k)
      if (locations[k] and locations[k]->is_locally_owned)
        points_of_cell[locations[k]->active_cell_index].push_back(k);
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::mark_collided_points(
    const dealii::DoFHandler<dim> &dof_handler_band,
    const VectorType              &level_set_band,
    const std::vector<double>     &values_at_points,
    const std::vector<double>     &cell_sizes,
    std::vector<unsigned int>     &status) const
  {
    AssertDimension(status.size(), n_owned);

    // Both rules consider a side of each point: the outer side (merge rule: the other phase
    // between two parts of the interface vanishes, e.g., merging droplets) and the inner side
    // (break-up rule: the phase between two parts of the interface vanishes, e.g., a neck, which
    // pinches off). Only points in a flow, which converges on this side, are candidates (the
    // positive part of the normal velocity difference over h on this side exceeds a quarter of
    // the magnitude of the velocity difference, i.e., relative to the point, the flow on this
    // side approaches it within an angle of about 75 degrees to the normal, e.g., two parts of
    // the interface pushed against each other; this is the condition "half of the speed" in the
    // frame of the mean velocity of the point and the probe and independent of a superposed
    // uniform translation), i.e., not the points of thin gaps or filaments in shear or rotating
    // flows, which the level set does not resolve. The owner of a point decides about it; the
    // pair test uses the owned and the ghost points (all points of the band).
    struct Side
    {
      // +1: outer side (merge rule), -1: inner side (break-up rule)
      double                     orientation;
      const std::vector<double> *approach;
      const std::vector<double> *convergence;
    };
    const std::array<Side, 2> sides{
      {Side{1., &approach, &convergence}, Side{-1., &inner_approach, &inner_convergence}}};

    // points, which have crossed a line of converging characteristics (see advect())
    std::vector<bool> is_collided(n_owned, false);
    if (crossed.size() == n_owned)
      for (unsigned int k = 0; k < n_owned; ++k)
        is_collided[k] = status[k] == 1 and crossed[k];

    for (const Side &side : sides)
      {
        const auto is_candidate = [&](const unsigned int k) {
          return status[k] == 1 and not is_collided[k] and side.convergence->size() == n_owned and
                 (*side.convergence)[k] > 0.25;
        };
        bool any_candidate = false;
        for (unsigned int k = 0; k < n_owned; ++k)
          any_candidate = any_candidate or is_candidate(k);
        if (not dealii::Utilities::MPI::logical_or(any_candidate, mpi_comm))
          continue;

        // approach of the owned and the ghost points
        const auto approach_of = [&](const unsigned int k) {
          return side.approach->size() == points.size() ? (*side.approach)[k] : 0.;
        };

        // direction from the point to the considered side
        const auto direction = [&](const unsigned int k) { return -side.orientation * normals[k]; };

        // distance of the rule: c_m h plus the approach of the flow on the side within one time
        // step (collisions within the time step)
        std::vector<double> distances(n_owned);
        for (unsigned int k = 0; k < n_owned; ++k)
          distances[k] = merge_distance * cell_sizes[k] + approach_of(k);

        // (a) ray test: towards the side, i.e., at the probe x + delta d (d: direction to the
        // side), the advected level set changes by less than delta / 4 in the direction of the
        // phase on this side (for a point on the interface, it decreases by about delta on the
        // outer side and increases by about delta on the inner side), i.e., the point lies
        // inside of the other phase or at a gap (merge rule) or a part of the phase (break-up
        // rule) thinner than about delta; the probe is evaluated in its cell of the band (by the
        // owner of the cell)
        std::vector<dealii::Point<dim>> probes(n_owned);
        std::vector<bool>               candidates(n_owned, false);
        for (unsigned int k = 0; k < n_owned; ++k)
          {
            candidates[k] = is_candidate(k);
            probes[k]     = candidates[k] ? points[k] + distances[k] * direction(k) : points[k];
          }
        std::vector<double> probe_values;
        std::vector<bool>   probe_found;
        evaluate_at_points(
          dof_handler_band, level_set_band, probes, candidates, probe_values, probe_found);

        std::vector<bool> is_collided_side(n_owned, false);
        for (unsigned int k = 0; k < n_owned; ++k)
          if (candidates[k] and probe_found[k] and
              side.orientation * (probe_values[k] - values_at_points[k]) > 0.25 * distances[k])
            is_collided_side[k] = true;

        // (b) pair test: a point of a different orientation (n_i . n_j < 1/2) is closer than the
        // sum of the approaches of the flow of the two points within the time step, and each of
        // the two points lies on the considered side of the other one (merge rule: back to back,
        // i.e., the gap between the two parts of the interface has closed within the time step;
        // break-up rule: face to face, i.e., the part of the phase between them has vanished)
        std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points;
        for (unsigned int k = 0; k < points.size(); ++k)
          indexed_points.emplace_back(points[k], k);
        const auto point_tree = dealii::pack_rtree(indexed_points);

        double max_approach = 0.;
        for (unsigned int k = 0; k < n_owned; ++k)
          max_approach = std::max(max_approach, approach_of(k));
        max_approach = dealii::Utilities::MPI::max(max_approach, mpi_comm);

        std::vector<std::pair<dealii::Point<dim>, unsigned int>> neighbors;
        for (unsigned int k = 0; k < n_owned; ++k)
          {
            if (not candidates[k] or is_collided_side[k])
              continue;

            const double       radius = approach_of(k) + max_approach;
            dealii::Point<dim> lower = points[k], upper = points[k];
            for (unsigned int d = 0; d < dim; ++d)
              {
                lower[d] -= radius;
                upper[d] += radius;
              }
            neighbors.clear();
            point_tree.query(boost::geometry::index::intersects(
                               dealii::BoundingBox<dim>(std::make_pair(lower, upper))),
                             std::back_inserter(neighbors));
            for (const auto &[point, j] : neighbors)
              if (j != k and point.distance(points[k]) < approach_of(k) + approach_of(j) and
                  normals[k] * normals[j] < 0.5 and direction(k) * (points[j] - points[k]) >= 0. and
                  direction(j) * (points[k] - points[j]) >= 0.)
                {
                  is_collided_side[k] = true;
                  break;
                }
          }

        for (unsigned int k = 0; k < n_owned; ++k)
          if (is_collided_side[k])
            is_collided[k] = true;
      }

    for (unsigned int k = 0; k < n_owned; ++k)
      if (is_collided[k])
        status[k] = 3;
  }

  template <int dim, typename number>
  typename NarrowBandInterfacePoints<dim, number>::Statistics
  NarrowBandInterfacePoints<dim, number>::locate(const dealii::DoFHandler<dim> &dof_handler_band,
                                                 const VectorType              &level_set_band,
                                                 const unsigned int             n_points_1d,
                                                 const std::vector<bool>       &is_cut_cell)
  {
    const auto &triangulation = dof_handler_band.get_triangulation();
    AssertDimension(is_cut_cell.size(), triangulation.n_active_cells());

    mpi_comm = dof_handler_band.get_mpi_communicator();
    Statistics statistics;

    const bool update_ghosts = not level_set_band.has_ghost_elements();
    if (update_ghosts)
      level_set_band.update_ghost_values();

    points_per_direction = n_points_1d;

    // 1) handover of the points to the processes owning their cells of the band (points outside
    // of the band are removed), assignment of the points to the locally owned cells of the band
    update_regions(dof_handler_band);
    const unsigned int n_points_before = dealii::Utilities::MPI::sum(n_owned, mpi_comm);
    migrate(dof_handler_band);
    statistics.n_points_outside = n_points_before - dealii::Utilities::MPI::sum(n_owned, mpi_comm);
    assign_points_to_cells(dof_handler_band);

    // 2) status of the owned points: 1: supported by the advected level set, 2: not supported,
    // i.e., |phi(x)| > c_s h or n . grad phi <= 0 at the point x (e.g., parts of the interface,
    // which are not resolved by the level set and have been lost by it)
    std::vector<unsigned int> status(n_owned, 0);
    std::vector<double>       values_at_points(n_owned, 0.), cell_sizes(n_owned, 0.);
    {
      dealii::Vector<number> values;
      for (const auto &cell : dof_handler_band.active_cell_iterators())
        {
          if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
            continue;

          const auto &cell_points = points_of_cell[cell->active_cell_index()];
          if (cell_points.empty())
            continue;

          const auto              &fe = cell->get_fe();
          const AffineCellMap<dim> map(cell);
          values.reinit(fe.n_dofs_per_cell());
          cell->get_dof_values(level_set_band, values);

          for (const unsigned int k : cell_points)
            {
              const dealii::Point<dim> unit_point = map.to_unit(points[k]);
              number                   value      = 0.;
              dealii::Tensor<1, dim>   unit_gradient;
              for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
                {
                  value += values[i] * fe.shape_value(i, unit_point);
                  unit_gradient += values[i] * fe.shape_grad(i, unit_point);
                }
              const dealii::Tensor<1, dim> gradient =
                map.inverse_jacobian_transposed * unit_gradient;

              const bool is_supported =
                std::abs(value) <= support_tolerance * map.cell_size and normals[k] * gradient > 0.;
              status[k]           = is_supported ? 1 : 2;
              values_at_points[k] = value;
              cell_sizes[k]       = map.cell_size;
            }
        }
    }

    // merge rule (status 3: collided points, removed) with the ghost points of the band
    if (merge_distance > 0.)
      {
        exchange_ghosts(/*with_approach=*/true);
        mark_collided_points(
          dof_handler_band, level_set_band, values_at_points, cell_sizes, status);
        clear_ghosts();
      }

    // removal of the points, which are not supported or collided
    {
      unsigned int n_kept = 0;
      for (unsigned int k = 0; k < n_owned; ++k)
        {
          if (status[k] == 2)
            ++statistics.n_unsupported_points;
          else if (status[k] == 3)
            ++statistics.n_collided_points;
          if (status[k] != 1)
            continue;

          points[n_kept]     = points[k];
          normals[n_kept]    = normals[k];
          ids[n_kept]        = ids[k];
          cell_sizes[n_kept] = cell_sizes[k];
          ++n_kept;
        }
      n_owned = n_kept;
      points.resize(n_kept);
      normals.resize(n_kept);
      ids.resize(n_kept);
      cell_sizes.resize(n_kept);
      approach.clear();
      convergence.clear();
      inner_approach.clear();
      inner_convergence.clear();
      crossed.clear();
      statistics.n_unsupported_points =
        dealii::Utilities::MPI::sum(statistics.n_unsupported_points, mpi_comm);
      statistics.n_collided_points =
        dealii::Utilities::MPI::sum(statistics.n_collided_points, mpi_comm);
    }

    // 3) minimum spacing (compression of the interface): a point is removed if a kept point with
    // the same orientation (n_i . n_j > 0) and a smaller id, i.e., an older point, is closer than
    // h / (3 n), the counterpart of the insertion at gaps larger than h / n (a new point is
    // farther than h / n from all points and is thus not removed again). Every removed point has
    // a kept point closer than h / (3 n). The decision of a point depends on the decisions of the
    // older points in its neighborhood: the owners decide about their points in the order of the
    // ids, as soon as the decisions of the older neighbors are known, and exchange the decisions
    // of their ghost points, until all points are decided (one or a few rounds); the result is
    // the same as for the sequential processing of all points in the order of their ids.
    exchange_ghosts(/*with_approach=*/false);
    std::vector<char> decision(n_owned, 0); // 0: undecided, 1: kept, 2: removed
    {
      const double spacing_factor = 1. / (3. * n_points_1d);

      std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points;
      indexed_points.reserve(points.size());
      for (unsigned int k = 0; k < points.size(); ++k)
        indexed_points.emplace_back(points[k], k);
      const auto point_tree = dealii::pack_rtree(indexed_points);

      // older neighbors of the same orientation within the minimum spacing of each owned point
      std::vector<std::vector<unsigned int>>                   older_neighbors(n_owned);
      std::vector<std::pair<dealii::Point<dim>, unsigned int>> neighbors;
      for (unsigned int k = 0; k < n_owned; ++k)
        {
          const double       min_distance = spacing_factor * cell_sizes[k];
          dealii::Point<dim> lower = points[k], upper = points[k];
          for (unsigned int d = 0; d < dim; ++d)
            {
              lower[d] -= min_distance;
              upper[d] += min_distance;
            }

          neighbors.clear();
          point_tree.query(boost::geometry::index::intersects(
                             dealii::BoundingBox<dim>(std::make_pair(lower, upper))),
                           std::back_inserter(neighbors));
          for (const auto &[point, j] : neighbors)
            if (ids[j] < ids[k] and point.distance(points[k]) < min_distance and
                normals[j] * normals[k] > 0.)
              older_neighbors[k].push_back(j);
        }

      std::vector<char> ghost_decision(points.size() - n_owned, 0);
      const auto        decision_of = [&](const unsigned int j) {
        return j < n_owned ? decision[j] : ghost_decision[j - n_owned];
      };
      while (true)
        {
          // the owned points are sorted by their ids, i.e., a chain of owned points is decided
          // in one pass
          bool any_undecided = false;
          for (unsigned int k = 0; k < n_owned; ++k)
            {
              if (decision[k] != 0)
                continue;
              bool has_kept = false, has_undecided = false;
              for (const unsigned int j : older_neighbors[k])
                {
                  has_kept      = has_kept or decision_of(j) == 1;
                  has_undecided = has_undecided or decision_of(j) == 0;
                }
              if (has_kept)
                decision[k] = 2;
              else if (not has_undecided)
                decision[k] = 1;
              else
                any_undecided = true;
            }
          if (not dealii::Utilities::MPI::logical_or(any_undecided, mpi_comm))
            break;
          exchange_ghost_flags(decision, ghost_decision);
        }

      for (unsigned int k = 0; k < n_owned; ++k)
        if (decision[k] == 2)
          ++statistics.n_spacing_removed_points;
      statistics.n_spacing_removed_points =
        dealii::Utilities::MPI::sum(statistics.n_spacing_removed_points, mpi_comm);
    }
    clear_ghosts();

    // 4) measure of the zero level set of the advected level set in the cells of the band
    // (weights of the penalty term, see get_surface_quadrature())
    {
      cell_interface_measure.assign(triangulation.n_active_cells(), 0.);
      // Note: the quadrature generator keeps a pointer to the quadrature collection.
      const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(n_points_1d)};
      dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                                 dof_handler_band,
                                                                                 level_set_band);
      for (const auto &cell : dof_handler_band.active_cell_iterators())
        {
          if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
            continue;
          quadrature_generator.generate(cell);
          const auto              &quadrature = quadrature_generator.get_surface_quadrature();
          const AffineCellMap<dim> map(cell);
          const double             det_jacobian = std::abs(dealii::determinant(map.jacobian));
          double                   measure      = 0.;
          for (unsigned int q = 0; q < quadrature.size(); ++q)
            measure += quadrature.weight(q) * det_jacobian *
                       (map.inverse_jacobian_transposed * quadrature.normal_vector(q)).norm();
          cell_interface_measure[cell->active_cell_index()] = measure;
        }
    }

    if (update_ghosts)
      level_set_band.zero_out_ghost_values();

    // 5) removal of the points closer than the minimum spacing
    {
      unsigned int n_kept = 0;
      for (unsigned int k = 0; k < n_owned; ++k)
        {
          if (decision[k] == 2)
            continue;

          points[n_kept]  = points[k];
          normals[n_kept] = normals[k];
          ids[n_kept]     = ids[k];
          ++n_kept;
        }
      n_owned = n_kept;
      points.resize(n_kept);
      normals.resize(n_kept);
      ids.resize(n_kept);
    }

    // 6), 7) assignment of the remaining points, ghost points, unresolved points and statistics
    // of the cells (new points are inserted into the gaps by insert_points() at the end of the
    // time step)
    assign_points_to_cells(dof_handler_band);
    exchange_ghosts(/*with_approach=*/false);
    n_spacing_removed_since_output += statistics.n_spacing_removed_points;
    last_statistics = statistics;
    update_unresolved_points(triangulation, is_cut_cell, mpi_comm);

    return last_statistics;
  }

  template <int dim, typename number>
  typename NarrowBandInterfacePoints<dim, number>::Statistics
  NarrowBandInterfacePoints<dim, number>::insert_points(
    const dealii::DoFHandler<dim> &dof_handler_cut,
    const VectorType              &level_set,
    const dealii::DoFHandler<dim> &dof_handler_band,
    const unsigned int             n_points_1d,
    const std::vector<bool>       *excluded_cells,
    const double                   unresolved_buffer,
    const double                   interpolation_distance,
    const double                   interpolation_max_angle,
    const bool                     level_set_insertion,
    const bool                     interpolation_fit)
  {
    Assert(located, dealii::ExcMessage("The points are not assigned to the cells."));
    AssertThrow(interpolation_distance < ghost_distance,
                dealii::ExcMessage("The gap interpolation distance must be smaller than the ghost "
                                   "distance of the interface points."));

    const auto &triangulation = dof_handler_cut.get_triangulation();
    mpi_comm                  = dof_handler_cut.get_mpi_communicator();

    // excluded cells: given cells and cells near unresolved points
    std::vector<bool> excluded(triangulation.n_active_cells(), false);
    const bool        use_exclusion = excluded_cells != nullptr or unresolved_buffer >= 0.;
    if (excluded_cells != nullptr)
      {
        AssertDimension(excluded_cells->size(), excluded.size());
        excluded = *excluded_cells;
      }
    if (unresolved_buffer >= 0.)
      {
        const auto near_unresolved =
          find_cells_near_unresolved_points(dof_handler_cut, unresolved_buffer);
        for (unsigned int i = 0; i < excluded.size(); ++i)
          excluded[i] = excluded[i] or near_unresolved[i];
      }
    unsigned int n_excluded_points = 0;

    // new points at the quadrature points of the zero level set of the locally owned cells with
    // DoFs, which are farther than h / n_points_1d from all points (owned and ghost points)
    std::vector<double> new_points_local;
    {
      const bool update_ghosts = not level_set.has_ghost_elements();
      if (update_ghosts)
        level_set.update_ghost_values();

      // gap filling by interpolation between neighboring points (first), then from the zero level
      // set (remaining gaps)
      std::vector<double> interpolated_points;
      unsigned int        n_rejected_interpolated = 0;
      unsigned int        n_open_gap_points       = 0;
      if (interpolation_distance > 0.)
        n_rejected_interpolated = pack_interpolated_gap_points(dof_handler_cut,
                                                               level_set,
                                                               n_points_1d,
                                                               interpolation_distance,
                                                               interpolated_points,
                                                               interpolation_max_angle,
                                                               interpolation_fit,
                                                               &n_open_gap_points);
      last_statistics.n_interpolated_points = dealii::Utilities::MPI::sum(
        static_cast<unsigned int>(interpolated_points.size() / (2 * dim)), mpi_comm);
      last_statistics.n_rejected_interpolated_points =
        dealii::Utilities::MPI::sum(n_rejected_interpolated, mpi_comm);
      last_statistics.n_open_gap_points = dealii::Utilities::MPI::sum(n_open_gap_points, mpi_comm);


      if (level_set_insertion)
        pack_gap_points(dof_handler_cut,
                        level_set,
                        n_points_1d,
                        new_points_local,
                        use_exclusion ? &excluded : nullptr,
                        &n_excluded_points,
                        /*trusted=*/unresolved_buffer >= 0.,
                        &interpolated_points);
      new_points_local.insert(new_points_local.begin(),
                              interpolated_points.begin(),
                              interpolated_points.end());

      if (update_ghosts)
        level_set.zero_out_ghost_values();
    }

    // owned points of a new generation (in the locally owned cut cells)
    clear_ghosts();
    ++generation;
    last_statistics.n_inserted_points += append_points(new_points_local);
    last_statistics.n_untrusted_gap_points =
      dealii::Utilities::MPI::sum(n_excluded_points, mpi_comm);

    // assignment of the owned points to the cells of the band, ghost points, unresolved points and
    // statistics of the cells (cut cells: cells with DoFs of dof_handler_cut)
    assign_points_to_cells(dof_handler_band);
    update_regions(dof_handler_band);
    exchange_ghosts(/*with_approach=*/false);

    // cut cells: cells with DoFs of dof_handler_cut, which contain a part of the zero level set
    // (the cells with DoFs may include cells without interface, e.g., the level set layers)
    std::vector<bool> is_cut_cell(triangulation.n_active_cells(), false);
    {
      const bool update_ghosts = not level_set.has_ghost_elements();
      if (update_ghosts)
        level_set.update_ghost_values();
      // Note: the quadrature generator keeps a pointer to the quadrature collection.
      const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(n_points_1d)};
      dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                                 dof_handler_cut,
                                                                                 level_set);
      for (const auto &cell : dof_handler_cut.active_cell_iterators())
        if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
          {
            quadrature_generator.generate(cell);
            is_cut_cell[cell->active_cell_index()] =
              quadrature_generator.get_surface_quadrature().size() > 0;
          }
      if (update_ghosts)
        level_set.zero_out_ghost_values();
    }
    update_unresolved_points(triangulation, is_cut_cell, mpi_comm);
    last_statistics.n_spacing_removed_points = n_spacing_removed_since_output;
    n_spacing_removed_since_output           = 0;
    print_statistics();

    return last_statistics;
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::update_unresolved_points(
    const dealii::Triangulation<dim> &triangulation,
    const std::vector<bool>          &is_cut_cell,
    const MPI_Comm                    mpi_comm)
  {
    AssertDimension(is_cut_cell.size(), triangulation.n_active_cells());

    Statistics &statistics                = last_statistics;
    statistics.n_unresolved_points        = 0;
    statistics.n_points_in_non_cut_cells  = 0;
    statistics.n_cut_cells_without_points = 0;

    // 6) points of the locally owned cells with a point of opposite orientation (n_i . n_j < 0,
    // owned or ghost point) closer than the unresolved distance: the interface is not resolved
    // (e.g., both sides of a thin filament or a tip), and the points are not used in the surface
    // quadrature
    is_unresolved.assign(n_owned, false);
    {
      std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points;
      indexed_points.reserve(points.size());
      for (unsigned int k = 0; k < points.size(); ++k)
        indexed_points.emplace_back(points[k], k);
      const auto point_tree = dealii::pack_rtree(indexed_points);

      std::vector<std::pair<dealii::Point<dim>, unsigned int>> neighbors;
      for (const auto &cell : triangulation.active_cell_iterators())
        {
          if (not cell->is_locally_owned())
            continue;

          const double h = unresolved_distance * cell->minimum_vertex_distance();
          for (const unsigned int k : points_of_cell[cell->active_cell_index()])
            {
              dealii::Point<dim> lower = points[k], upper = points[k];
              for (unsigned int d = 0; d < dim; ++d)
                {
                  lower[d] -= h;
                  upper[d] += h;
                }

              neighbors.clear();
              point_tree.query(boost::geometry::index::intersects(
                                 dealii::BoundingBox<dim>(std::make_pair(lower, upper))),
                               std::back_inserter(neighbors));
              for (const auto &[point, j] : neighbors)
                if (point.distance(points[k]) < h and normals[j] * normals[k] < 0.)
                  {
                    is_unresolved[k] = true;
                    ++statistics.n_unresolved_points;
                    break;
                  }
            }
        }
    }

    // 7) statistics of the cells: usable points in cells, which are not cut (not used), cut
    // cells without usable points (zero level set used)
    for (const auto &cell : triangulation.active_cell_iterators())
      {
        if (not cell->is_locally_owned())
          continue;

        const unsigned int index = cell->active_cell_index();
        const unsigned int n_usable_points =
          std::count_if(points_of_cell[index].begin(),
                        points_of_cell[index].end(),
                        [&](const unsigned int k) { return not is_unresolved[k]; });
        if (is_cut_cell[index] and n_usable_points == 0)
          ++statistics.n_cut_cells_without_points;
        if (not is_cut_cell[index])
          statistics.n_points_in_non_cut_cells += n_usable_points;
      }

    statistics.n_points = dealii::Utilities::MPI::sum(n_owned, mpi_comm);
    statistics.n_points_in_non_cut_cells =
      dealii::Utilities::MPI::sum(statistics.n_points_in_non_cut_cells, mpi_comm);
    statistics.n_cut_cells_without_points =
      dealii::Utilities::MPI::sum(statistics.n_cut_cells_without_points, mpi_comm);
    statistics.n_unresolved_points =
      dealii::Utilities::MPI::sum(statistics.n_unresolved_points, mpi_comm);

    located = true;
  }

  template <int dim, typename number>
  void
  NarrowBandInterfacePoints<dim, number>::print_statistics() const
  {
    const Statistics  &statistics = last_statistics;
    std::ostringstream str;
    str << "interface points: " << statistics.n_points << " (" << statistics.n_inserted_points
        << " new, " << statistics.n_spacing_removed_points << " removed (spacing), "
        << statistics.n_points_outside << " outside of the band, "
        << statistics.n_unsupported_points << " not supported";
    if (statistics.n_collided_points > 0)
      str << ", " << statistics.n_collided_points << " collided";
    str << "), " << statistics.n_points_in_non_cut_cells << " in cells, which are not cut, "
        << statistics.n_cut_cells_without_points << " cut cells without points, "
        << statistics.n_unresolved_points << " unresolved points";
    if (statistics.n_untrusted_gap_points > 0)
      str << ", " << statistics.n_untrusted_gap_points << " gap points not inserted (untrusted)";
    if (statistics.n_interpolated_points + statistics.n_rejected_interpolated_points > 0)
      str << ", " << statistics.n_interpolated_points << " interpolated ("
          << statistics.n_rejected_interpolated_points << " rejected)";
    if (statistics.n_open_gap_points > 0)
      str << ", " << statistics.n_open_gap_points << " gap points not interpolated";
    Journal::print_line(pcout, str.str(), "narrow_band");
  }

  template <int dim, typename number>
  bool
  NarrowBandInterfacePoints<dim, number>::is_located() const
  {
    return located;
  }

  template <int dim, typename number>
  dealii::NonMatching::ImmersedSurfaceQuadrature<dim>
  NarrowBandInterfacePoints<dim, number>::get_surface_quadrature(
    const typename dealii::Triangulation<dim>::cell_iterator &cell) const
  {
    Assert(located, dealii::ExcMessage("The points are not assigned to the cells."));

    dealii::NonMatching::ImmersedSurfaceQuadrature<dim> quadrature;

    const unsigned int index = cell->active_cell_index();
    if (index >= points_of_cell.size() or points_of_cell[index].empty())
      return quadrature;

    // reference normal n_ref = J^T n / |J^T n| and reference weight w_ref = w |J^T n| / |det J|,
    // such that JxW = w_ref |det J| |J^{-T} n_ref| = w
    const AffineCellMap<dim> map(cell);
    const double             det_jacobian = std::abs(dealii::determinant(map.jacobian));

    // weight of the points: equal share of the measure of the zero level set of the advected
    // level set in the cell (if the zero level set does not cut the cell: (h / n)^(dim-1))
    const unsigned int n_usable_points =
      std::count_if(points_of_cell[index].begin(),
                    points_of_cell[index].end(),
                    [&](const unsigned int k) { return not is_unresolved[k]; });
    double weight = std::pow(map.cell_size / points_per_direction, static_cast<double>(dim - 1));
    if (n_usable_points > 0 and index < cell_interface_measure.size() and
        cell_interface_measure[index] > 0.)
      weight = cell_interface_measure[index] / n_usable_points;

    for (const unsigned int k : points_of_cell[index])
      {
        if (is_unresolved[k])
          continue;

        dealii::Point<dim> unit_point = map.to_unit(points[k]);
        for (unsigned int d = 0; d < dim; ++d)
          unit_point[d] = std::clamp(unit_point[d], 0., 1.);

        const dealii::Tensor<1, dim> normal = dealii::transpose(map.jacobian) * normals[k];
        const double                 norm   = normal.norm();

        quadrature.push_back(unit_point, weight * norm / det_jacobian, normal / norm);
      }

    return quadrature;
  }

  template <int dim, typename number>
  typename NarrowBandInterfacePoints<dim, number>::ProjectionStatistics
  NarrowBandInterfacePoints<dim, number>::for_each_unresolved_cell(
    const dealii::Mapping<dim>    &mapping,
    const dealii::DoFHandler<dim> &dof_handler,
    const VectorType              &level_set_advected,
    const double                   buffer,
    const unsigned int             n_subdivisions,
    const UnresolvedCellFunction  &function) const
  {
    Assert(located, dealii::ExcMessage("The points are not assigned to the cells."));
    AssertThrow(buffer + unresolved_distance < ghost_distance,
                dealii::ExcMessage("The ghost distance of the interface points must exceed the "
                                   "buffer of the subcell distance plus the unresolved distance."));

    // distance relative to the cell size, beyond which the signed distance must have the sign of
    // the advected level set
    constexpr double sign_check_distance = 0.25;

    ProjectionStatistics statistics;
    const MPI_Comm       mpi_comm = dof_handler.get_mpi_communicator();

    // Note: no early return without points (the statistics are summed over all processes).

    std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points;
    indexed_points.reserve(points.size());
    for (unsigned int k = 0; k < points.size(); ++k)
      indexed_points.emplace_back(points[k], k);
    const auto point_tree = dealii::pack_rtree(indexed_points);

    // unresolved points (a point of opposite orientation closer than the unresolved distance),
    // evaluated on demand with the cell size of the querying cell (-1: unknown)
    std::vector<signed char>                                 unresolved(points.size(), -1);
    std::vector<std::pair<dealii::Point<dim>, unsigned int>> candidates, neighbors;
    const auto is_unresolved_point = [&](const unsigned int k, const double h) {
      if (unresolved[k] < 0)
        {
          const double       distance = unresolved_distance * h;
          dealii::Point<dim> lower = points[k], upper = points[k];
          for (unsigned int d = 0; d < dim; ++d)
            {
              lower[d] -= distance;
              upper[d] += distance;
            }
          neighbors.clear();
          point_tree.query(boost::geometry::index::intersects(
                             dealii::BoundingBox<dim>(std::make_pair(lower, upper))),
                           std::back_inserter(neighbors));
          unresolved[k] = 0;
          for (const auto &[point, j] : neighbors)
            if (point.distance(points[k]) < distance and normals[j] * normals[k] < 0.)
              {
                unresolved[k] = 1;
                break;
              }
        }
      return unresolved[k] == 1;
    };

    std::unique_ptr<dealii::FEValues<dim>> fe_values;
    dealii::Vector<double>                 values_advected;
    std::vector<double>                    distances;

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        // cells closer than buffer h to an unresolved point
        const double h          = cell->minimum_vertex_distance();
        auto         box        = cell->bounding_box();
        bool         unresolved = false;
        box.extend(buffer * h);
        candidates.clear();
        point_tree.query(boost::geometry::index::intersects(box), std::back_inserter(candidates));
        for (const auto &[point, k] : candidates)
          if (is_unresolved_point(k, h))
            {
              unresolved = true;
              break;
            }
        if (not unresolved)
          continue;

        const auto        &fe     = cell->get_fe();
        const unsigned int n_dofs = fe.n_dofs_per_cell();
        if (not fe_values or fe_values->get_fe().n_dofs_per_cell() != n_dofs)
          fe_values = std::make_unique<dealii::FEValues<dim>>(
            mapping,
            fe,
            dealii::QIterated<dim>(dealii::QGauss<1>(fe.degree + 1), n_subdivisions),
            dealii::update_values | dealii::update_quadrature_points | dealii::update_JxW_values);
        fe_values->reinit(cell);
        const unsigned int n_q_points = fe_values->n_quadrature_points;

        values_advected.reinit(n_dofs);
        cell->get_dof_values(level_set_advected, values_advected);

        // signed distance at x to the patches of the radius patch_radius * h / n with the sign of
        // the advected level set at x beyond the edges of the patches
        const double radius   = patch_radius * h / points_per_direction;
        const auto   distance = [&](const dealii::Point<dim> &x, const double advected) {
          return signed_distance_to_patches<dim, number>(
            x, radius, point_tree, normals, advected > 0. ? 1. : (advected < 0. ? -1. : 0.));
        };

        // signed distance at the quadrature points; sign check against the advected level set
        // away from the points
        distances.resize(n_q_points);
        bool consistent = true;
        for (unsigned int q = 0; q < n_q_points; ++q)
          {
            double advected = 0.;
            for (unsigned int i = 0; i < n_dofs; ++i)
              advected += values_advected[i] * fe_values->shape_value(i, q);

            distances[q] = distance(fe_values->quadrature_point(q), advected);

            if (std::abs(distances[q]) > sign_check_distance * h and advected * distances[q] < 0.)
              consistent = false;
          }

        if (not consistent)
          {
            ++statistics.n_rejected_cells;
            continue;
          }

        function(cell, *fe_values, distances);

        ++statistics.n_cells;
      }

    statistics.n_cells = dealii::Utilities::MPI::sum(statistics.n_cells, mpi_comm);
    statistics.n_rejected_cells =
      dealii::Utilities::MPI::sum(statistics.n_rejected_cells, mpi_comm);
    return statistics;
  }

  template <int dim, typename number>
  std::vector<dealii::Point<dim>>
  NarrowBandInterfacePoints<dim, number>::get_points() const
  {
    return std::vector<dealii::Point<dim>>(points.begin(), points.begin() + n_owned);
  }

  template <int dim, typename number>
  std::vector<dealii::Tensor<1, dim>>
  NarrowBandInterfacePoints<dim, number>::get_normals() const
  {
    return std::vector<dealii::Tensor<1, dim>>(normals.begin(), normals.begin() + n_owned);
  }

  template <int dim, typename number>
  const std::vector<bool> &
  NarrowBandInterfacePoints<dim, number>::get_unresolved_flags() const
  {
    return is_unresolved;
  }

  template class NarrowBandInterfacePoints<1, double>;
  template class NarrowBandInterfacePoints<2, double>;
  template class NarrowBandInterfacePoints<3, double>;
} // namespace MeltPoolDG::LevelSet

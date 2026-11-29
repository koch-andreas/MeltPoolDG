#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/hp/q_collection.h>

#include <deal.II/non_matching/quadrature_generator.h>

#include <meltpooldg/level_set/narrow_band_interface_search.hpp>
#include <meltpooldg/level_set/narrow_band_utilities.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>

namespace MeltPoolDG::LevelSet
{
  template <int dim, typename number>
  NarrowBandInterfaceSearch<dim, number>::NarrowBandInterfaceSearch(
    const dealii::DoFHandler<dim> &dof_handler_cut,
    const VectorType              &level_set_cut,
    const dealii::DoFHandler<dim> &dof_handler_region,
    const double                   search_radius_factor)
  {
    using namespace NarrowBand;
    using namespace NarrowBand::internal;

    const auto &fe_cut = dof_handler_cut.get_fe_collection()[ActiveFEIndex::cut];
    AssertThrow(fe_cut.n_dofs_per_cell() > 0,
                dealii::ExcMessage("The interface search requires the cut DoFHandler."));

    const unsigned int fe_degree = fe_cut.degree;
    const unsigned int n_dofs    = fe_cut.n_dofs_per_cell();
    basis                        = std::make_unique<TensorProductBasis<dim>>(fe_cut);
    const MPI_Comm mpi_comm      = dof_handler_cut.get_mpi_communicator();

    // 0) Region of the locally owned cells with DoFs of the region DoFHandler: bounding boxes of
    // the cells in tiles of 8 cells, which are enlarged by the search radius; R-tree of the
    // regions of all processes
    std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>> process_regions;
    {
      double max_cell_size = 0.;
      for (const auto &cell : dof_handler_region.active_cell_iterators())
        if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
          max_cell_size = std::max(max_cell_size, cell->minimum_vertex_distance());
      max_cell_size = dealii::Utilities::MPI::max(max_cell_size, mpi_comm);

      const double                                              tile_size = 8. * max_cell_size;
      std::map<std::array<long, dim>, dealii::BoundingBox<dim>> tiles;
      for (const auto &cell : dof_handler_region.active_cell_iterators())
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
          box.extend(search_radius_factor * max_cell_size);
          local_region.push_back(box);
        }

      const auto regions = dealii::Utilities::MPI::all_gather(mpi_comm, local_region);
      for (unsigned int rank = 0; rank < regions.size(); ++rank)
        for (const auto &box : regions[rank])
          process_regions.emplace_back(box, rank);
    }
    const auto region_tree = dealii::pack_rtree(process_regions);
    std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>> intersecting_regions;

    // 1) Data of the locally owned cut cells (cell size, origin, Jacobian, DoF values and
    // quadrature points of the interface), packed into a vector for each process, whose region
    // contains the cut cell.
    std::map<unsigned int, std::vector<double>> send_data;
    {
      const bool update_ghosts = not level_set_cut.has_ghost_elements();
      if (update_ghosts)
        level_set_cut.update_ghost_values();

      const dealii::hp::QCollection<1> q_collection(dealii::QGauss<1>(fe_degree + 1));
      dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                                 dof_handler_cut,
                                                                                 level_set_cut);
      dealii::Vector<number>                                values(n_dofs);

      for (const auto &cell : dof_handler_cut.active_cell_iterators())
        {
          if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
            continue;

          quadrature_generator.generate(cell);
          const auto &points = quadrature_generator.get_surface_quadrature().get_points();

          const AffineCellMap<dim> map(cell);
          cell->get_dof_values(level_set_cut, values);

          std::vector<double> local_data;

          local_data.push_back(map.cell_size);
          for (unsigned int d = 0; d < dim; ++d)
            local_data.push_back(map.origin[d]);
          for (unsigned int i = 0; i < dim; ++i)
            for (unsigned int j = 0; j < dim; ++j)
              local_data.push_back(map.jacobian[i][j]);
          for (unsigned int i = 0; i < n_dofs; ++i)
            local_data.push_back(values[i]);
          local_data.push_back(points.size());
          for (const auto &unit_point : points)
            {
              const dealii::Point<dim> point = map.to_real(unit_point);
              for (unsigned int d = 0; d < dim; ++d)
                local_data.push_back(point[d]);
            }

          // processes, whose region intersects the cut cell (each process once)
          intersecting_regions.clear();
          region_tree.query(boost::geometry::index::intersects(cell->bounding_box()),
                            std::back_inserter(intersecting_regions));
          std::vector<unsigned int> ranks;
          for (const auto &region : intersecting_regions)
            ranks.push_back(region.second);
          std::sort(ranks.begin(), ranks.end());
          ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
          for (const unsigned int rank : ranks)
            {
              auto &data = send_data[rank];
              data.insert(data.end(), local_data.begin(), local_data.end());
            }
        }

      if (update_ghosts)
        level_set_cut.zero_out_ghost_values();
    }

    // 2) Data of the cut cells of all processes in the region of this process (exchange between
    // the processes with overlapping regions), bounding boxes of the cut cells and quadrature
    // points of the interface.
    std::vector<std::pair<dealii::Point<dim>, unsigned int>> interface_points;
    for (const auto &[rank, data_of_process] :
         dealii::Utilities::MPI::some_to_some(mpi_comm, send_data))
      for (std::size_t k = 0; k < data_of_process.size();)
        {
          const double       cell_size = data_of_process[k++];
          dealii::Point<dim> origin;
          for (unsigned int d = 0; d < dim; ++d)
            origin[d] = data_of_process[k++];
          dealii::Tensor<2, dim> jacobian;
          for (unsigned int i = 0; i < dim; ++i)
            for (unsigned int j = 0; j < dim; ++j)
              jacobian[i][j] = data_of_process[k++];

          CutCellData cut_cell{AffineCellMap<dim>(origin, jacobian, cell_size),
                               dealii::Vector<number>(n_dofs),
                               {}};
          for (unsigned int i = 0; i < n_dofs; ++i)
            cut_cell.values[i] = data_of_process[k++];

          const unsigned int n_points = static_cast<unsigned int>(data_of_process[k++]);
          for (unsigned int q = 0; q < n_points; ++q)
            {
              dealii::Point<dim> point;
              for (unsigned int d = 0; d < dim; ++d)
                point[d] = data_of_process[k++];
              cut_cell.interface_points.push_back(point);
              interface_points.emplace_back(point, cut_cells.size());
            }

          // bounding box of the parallelepiped (slightly enlarged)
          dealii::Point<dim> lower = origin, upper = origin;
          for (unsigned int v = 0; v < dealii::GeometryInfo<dim>::vertices_per_cell; ++v)
            {
              dealii::Point<dim> unit_vertex;
              for (unsigned int d = 0; d < dim; ++d)
                unit_vertex[d] = (v >> d) & 1U;
              const dealii::Point<dim> vertex = cut_cell.map.to_real(unit_vertex);
              for (unsigned int d = 0; d < dim; ++d)
                {
                  lower[d] = std::min(lower[d], vertex[d]);
                  upper[d] = std::max(upper[d], vertex[d]);
                }
            }
          dealii::BoundingBox<dim> box(std::make_pair(lower, upper));
          box.extend(1e-10 * cell_size);
          boxes.emplace_back(box, cut_cells.size());

          cut_cells.emplace_back(std::move(cut_cell));
        }

    local_interface  = not interface_points.empty();
    global_interface = dealii::Utilities::MPI::logical_or(local_interface, mpi_comm);

    box_tree   = dealii::pack_rtree(boxes);
    point_tree = dealii::pack_rtree(interface_points);
  }

  template <int dim, typename number>
  bool
  NarrowBandInterfaceSearch<dim, number>::has_global_interface() const
  {
    return global_interface;
  }

  template <int dim, typename number>
  bool
  NarrowBandInterfaceSearch<dim, number>::has_interface() const
  {
    return local_interface;
  }

  template <int dim, typename number>
  typename NarrowBandInterfaceSearch<dim, number>::ClosestPoint
  NarrowBandInterfaceSearch<dim, number>::closest_point(const dealii::Point<dim> &x) const
  {
    using namespace NarrowBand::internal;

    Assert(local_interface, dealii::ExcMessage("No interface in the region of this process."));

    // number of nearest quadrature points of the interface, whose cut cells are candidates of the
    // closest-point search
    constexpr unsigned int n_nearest_points = n_nearest_interface_points<dim>();

    std::vector<std::pair<dealii::Point<dim>, unsigned int>> nearest_points;
    point_tree.query(boost::geometry::index::nearest(x, n_nearest_points),
                     std::back_inserter(nearest_points));

    std::vector<unsigned int> candidates;
    for (const auto &point : nearest_points)
      candidates.push_back(point.second);
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

    // candidates in the order of the distance of x to their bounding boxes, which bounds the
    // distance to the interface in the cell from below: the search stops, once this bound exceeds
    // the minimum distance found so far
    std::vector<std::pair<double, unsigned int>> sorted_candidates;
    for (const unsigned int c : candidates)
      sorted_candidates.emplace_back(std::max(0., boxes[c].first.signed_distance(x)), c);
    std::sort(sorted_candidates.begin(), sorted_candidates.end());

    ClosestPoint result;
    result.distance = std::numeric_limits<number>::max();
    for (const auto &[box_distance, c] : sorted_candidates)
      {
        if (box_distance > result.distance)
          break;

        const auto [y, distance, n_iterations] = search_closest_point(*basis, cut_cells[c], x);
        (void)n_iterations;
        if (distance < result.distance)
          {
            result.point                 = y;
            result.distance              = distance;
            result.cell                  = c;
            const auto [value, gradient] = evaluate(*basis, cut_cells[c], y);
            result.value                 = value;
            result.gradient              = gradient;
          }
      }
    return result;
  }

  template <int dim, typename number>
  int
  NarrowBandInterfaceSearch<dim, number>::locate(const dealii::Point<dim> &x,
                                                 const dealii::Point<dim> &preferred_origin,
                                                 const double              cell_size) const
  {
    std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>> containing_boxes;
    box_tree.query(boost::geometry::index::intersects(x), std::back_inserter(containing_boxes));

    int located_cell = -1;
    for (const auto &box : containing_boxes)
      {
        const auto &cut_cell   = cut_cells[box.second];
        const auto  unit_point = cut_cell.map.to_unit(x);
        bool        is_inside  = true;
        for (unsigned int d = 0; d < dim; ++d)
          if (unit_point[d] < -1e-10 or unit_point[d] > 1. + 1e-10)
            is_inside = false;
        if (not is_inside)
          continue;

        if (located_cell < 0)
          located_cell = box.second;
        if (cut_cell.map.origin.distance(preferred_origin) < 1e-10 * cell_size)
          return box.second;
      }
    return located_cell;
  }

  template <int dim, typename number>
  const std::vector<typename NarrowBandInterfaceSearch<dim, number>::CutCellData> &
  NarrowBandInterfaceSearch<dim, number>::get_cut_cells() const
  {
    return cut_cells;
  }

  template <int dim, typename number>
  const NarrowBand::internal::TensorProductBasis<dim> &
  NarrowBandInterfaceSearch<dim, number>::get_basis() const
  {
    return *basis;
  }

  template class NarrowBandInterfaceSearch<1, double>;
  template class NarrowBandInterfaceSearch<2, double>;
  template class NarrowBandInterfaceSearch<3, double>;
} // namespace MeltPoolDG::LevelSet

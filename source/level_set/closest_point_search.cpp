#include <deal.II/base/exceptions.h>
#include <deal.II/base/geometry_info.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgq.h>

#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/full_matrix.h>

#include <deal.II/non_matching/quadrature_generator.h>

#include <meltpooldg/level_set/closest_point_search.hpp>

#include <algorithm>
#include <iterator>
#include <limits>
#include <tuple>

namespace MeltPoolDG::LevelSet
{
  template <int dim, typename number>
  ClosestPointSearch<dim, number>::ClosestPointSearch(const dealii::DoFHandler<dim> &dof_handler,
                                                      const VectorType              &level_set,
                                                      const unsigned int             n_points_1d)
  {
    using namespace ClosestPointTools;

    const auto        &fe        = dof_handler.get_fe();
    const unsigned int fe_degree = fe.degree;
    const unsigned int n_dofs    = fe.n_dofs_per_cell();
    const MPI_Comm     mpi_comm  = dof_handler.get_mpi_communicator();

    // The polynomial of a cell is represented in the lexicographic Lagrange basis of FE_DGQ, which
    // spans the same space as FE_Q: the coefficients are the values at the support points of
    // FE_DGQ.
    const dealii::FE_DGQ<dim> fe_lexicographic(fe_degree);
    basis = std::make_unique<TensorProductBasis<dim>>(fe_lexicographic);

    dealii::FullMatrix<double> to_lexicographic(n_dofs, n_dofs);
    for (unsigned int i = 0; i < n_dofs; ++i)
      for (unsigned int j = 0; j < n_dofs; ++j)
        to_lexicographic(i, j) = fe.shape_value(j, fe_lexicographic.get_unit_support_points()[i]);

    // 1) Data of the locally owned cut cells (cell size, origin, Jacobian, coefficients of the
    // polynomial and quadrature points of the zero level set).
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
      dealii::Vector<double> values(n_dofs), values_lexicographic(n_dofs);

      for (const auto &cell : dof_handler.active_cell_iterators())
        {
          if (not cell->is_locally_owned())
            continue;

          quadrature_generator.generate(cell);
          const auto &unit_points = quadrature_generator.get_surface_quadrature().get_points();
          if (unit_points.empty())
            continue;

          const AffineCellMap<dim> map(cell);
          cell->get_dof_values(level_set, values);
          to_lexicographic.vmult(values_lexicographic, values);

          local_data.push_back(map.cell_size);
          for (unsigned int d = 0; d < dim; ++d)
            local_data.push_back(map.origin[d]);
          for (unsigned int i = 0; i < dim; ++i)
            for (unsigned int j = 0; j < dim; ++j)
              local_data.push_back(map.jacobian[i][j]);
          for (unsigned int i = 0; i < n_dofs; ++i)
            local_data.push_back(values_lexicographic[i]);
          local_data.push_back(unit_points.size());
          for (const auto &unit_point : unit_points)
            {
              const dealii::Point<dim> point = map.to_real(unit_point);
              for (unsigned int d = 0; d < dim; ++d)
                local_data.push_back(point[d]);
            }
        }

      if (update_ghosts)
        level_set.zero_out_ghost_values();
    }

    // 2) Cut cells of all processes, bounding boxes of the cut cells and quadrature points of the
    // zero level set.
    std::vector<std::pair<dealii::Point<dim>, unsigned int>> interface_points;
    for (const auto &data : dealii::Utilities::MPI::all_gather(mpi_comm, local_data))
      for (std::size_t k = 0; k < data.size();)
        {
          const double       cell_size = data[k++];
          dealii::Point<dim> origin;
          for (unsigned int d = 0; d < dim; ++d)
            origin[d] = data[k++];
          dealii::Tensor<2, dim> jacobian;
          for (unsigned int i = 0; i < dim; ++i)
            for (unsigned int j = 0; j < dim; ++j)
              jacobian[i][j] = data[k++];

          CutCellData cut_cell{AffineCellMap<dim>(origin, jacobian, cell_size),
                               dealii::Vector<number>(n_dofs),
                               {}};
          for (unsigned int i = 0; i < n_dofs; ++i)
            cut_cell.values[i] = data[k++];

          const unsigned int n_points = static_cast<unsigned int>(data[k++]);
          for (unsigned int q = 0; q < n_points; ++q)
            {
              dealii::Point<dim> point;
              for (unsigned int d = 0; d < dim; ++d)
                point[d] = data[k++];
              cut_cell.interface_points.push_back(point);
              interface_points.emplace_back(point, cut_cells.size());
            }

          // bounding box of the parallelepiped
          dealii::Point<dim> lower = origin, upper = origin;
          for (const unsigned int v : dealii::GeometryInfo<dim>::vertex_indices())
            {
              const dealii::Point<dim> vertex =
                cut_cell.map.to_real(dealii::GeometryInfo<dim>::unit_cell_vertex(v));
              for (unsigned int d = 0; d < dim; ++d)
                {
                  lower[d] = std::min(lower[d], vertex[d]);
                  upper[d] = std::max(upper[d], vertex[d]);
                }
            }
          boxes.emplace_back(dealii::BoundingBox<dim>(std::make_pair(lower, upper)),
                             cut_cells.size());

          cut_cells.emplace_back(std::move(cut_cell));
        }

    box_tree   = dealii::pack_rtree(boxes);
    point_tree = dealii::pack_rtree(interface_points);
  }

  template <int dim, typename number>
  bool
  ClosestPointSearch<dim, number>::has_interface() const
  {
    // all processes hold all cut cells
    return not cut_cells.empty();
  }

  template <int dim, typename number>
  number
  ClosestPointSearch<dim, number>::distance(const dealii::Point<dim> &x) const
  {
    number min_distance = std::numeric_limits<number>::infinity();
    if (cut_cells.empty())
      return min_distance;

    // lower bound of the distance to the zero level set in a cell: distance to its bounding box
    const auto box_distance = [&](const unsigned int c) {
      return std::max(0., boxes[c].first.signed_distance(x));
    };

    // search the candidates in the order of the lower bound, until it exceeds the minimum
    // distance found so far
    const auto search = [&](std::vector<std::pair<number, unsigned int>> &candidates) {
      std::sort(candidates.begin(), candidates.end());
      for (const auto &[lower_bound, c] : candidates)
        {
          if (lower_bound >= min_distance)
            break;
          // the closest point itself and the number of iterations are not needed
          const number distance_c =
            std::get<1>(ClosestPointTools::search_closest_point(*basis, cut_cells[c], x));
          min_distance = std::min(min_distance, distance_c);
        }
    };

    // (1) cells of the nearest quadrature points of the zero level set
    std::vector<std::pair<dealii::Point<dim>, unsigned int>> nearest_points;
    point_tree.query(
      boost::geometry::index::nearest(x, ClosestPointTools::n_nearest_interface_points<dim>()),
      std::back_inserter(nearest_points));

    std::vector<unsigned int> searched_cells;
    for (const auto &point : nearest_points)
      searched_cells.push_back(point.second);
    std::sort(searched_cells.begin(), searched_cells.end());
    searched_cells.erase(std::unique(searched_cells.begin(), searched_cells.end()),
                         searched_cells.end());

    std::vector<std::pair<number, unsigned int>> candidates;
    for (const unsigned int c : searched_cells)
      candidates.emplace_back(box_distance(c), c);
    search(candidates);

    // (2) all other cells, whose bounding box is closer than the minimum distance
    dealii::Point<dim> lower = x, upper = x;
    for (unsigned int d = 0; d < dim; ++d)
      {
        lower[d] -= min_distance;
        upper[d] += min_distance;
      }
    std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>> intersecting_boxes;
    box_tree.query(boost::geometry::index::intersects(
                     dealii::BoundingBox<dim>(std::make_pair(lower, upper))),
                   std::back_inserter(intersecting_boxes));

    candidates.clear();
    for (const auto &box : intersecting_boxes)
      if (not std::binary_search(searched_cells.begin(), searched_cells.end(), box.second))
        candidates.emplace_back(box_distance(box.second), box.second);
    search(candidates);

    return min_distance;
  }

  template <int dim, typename number>
  const std::vector<typename ClosestPointSearch<dim, number>::CutCellData> &
  ClosestPointSearch<dim, number>::get_cut_cells() const
  {
    return cut_cells;
  }

  template class ClosestPointSearch<1, double>;
  template class ClosestPointSearch<2, double>;
  template class ClosestPointSearch<3, double>;
} // namespace MeltPoolDG::LevelSet

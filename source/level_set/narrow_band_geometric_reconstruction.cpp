#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/non_matching/quadrature_generator.h>

#include <deal.II/numerics/rtree.h>

#include <meltpooldg/level_set/narrow_band_closest_point_tools.hpp>
#include <meltpooldg/level_set/narrow_band_geometric_reconstruction.hpp>
#include <meltpooldg/level_set/narrow_band_utilities.hpp>
#include <meltpooldg/utilities/journal.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  using namespace NarrowBand::internal;

  namespace
  {
    /**
     * Discrete interface of a discontinuous level set: the union of the zero level sets of the
     * cells (polynomial and quadrature points of the interface of each cell). The data of the
     * locally owned cells is collected, gathered from all processes and stored in an R-tree of the
     * points.
     */
    template <int dim, typename number>
    class DiscreteInterface
    {
    public:
      DiscreteInterface(const unsigned int n_dofs, const unsigned int n_nearest_points)
        : n_dofs(n_dofs)
        , n_nearest_points(n_nearest_points)
      {}

      /**
       * Add the zero level set of a locally owned cell.
       */
      void
      add_cell(const AffineCellMap<dim>              &map,
               const dealii::Vector<number>          &values,
               const std::vector<dealii::Point<dim>> &points)
      {
        AssertDimension(values.size(), n_dofs);
        local_cell_data.push_back(map.cell_size);
        for (unsigned int d = 0; d < dim; ++d)
          local_cell_data.push_back(map.origin[d]);
        for (unsigned int i = 0; i < dim; ++i)
          for (unsigned int j = 0; j < dim; ++j)
            local_cell_data.push_back(map.jacobian[i][j]);
        for (unsigned int i = 0; i < n_dofs; ++i)
          local_cell_data.push_back(values[i]);
        local_cell_data.push_back(points.size());
        for (const auto &point : points)
          for (unsigned int d = 0; d < dim; ++d)
            local_cell_data.push_back(point[d]);
        ++n_local_cells;
      }

      /**
       * Gather the data of all processes and build the R-tree. Returns the global number of cells
       * with a zero level set.
       */
      unsigned int
      gather(const MPI_Comm mpi_comm)
      {
        std::vector<double> local_data;
        local_data.reserve(local_cell_data.size() + 1);
        local_data.push_back(n_local_cells);
        local_data.insert(local_data.end(), local_cell_data.begin(), local_cell_data.end());

        std::vector<std::pair<dealii::Point<dim>, unsigned int>> entries;

        for (const auto &data_of_process : dealii::Utilities::MPI::all_gather(mpi_comm, local_data))
          {
            std::size_t        k       = 0;
            const unsigned int n_cells = static_cast<unsigned int>(data_of_process[k++]);
            for (unsigned int c = 0; c < n_cells; ++c)
              {
                const double       cell_size = data_of_process[k++];
                dealii::Point<dim> origin;
                for (unsigned int d = 0; d < dim; ++d)
                  origin[d] = data_of_process[k++];
                dealii::Tensor<2, dim> jacobian;
                for (unsigned int i = 0; i < dim; ++i)
                  for (unsigned int j = 0; j < dim; ++j)
                    jacobian[i][j] = data_of_process[k++];

                CutCellData<dim, number> cell{AffineCellMap<dim>(origin, jacobian, cell_size),
                                              dealii::Vector<number>(n_dofs),
                                              {}};
                for (unsigned int i = 0; i < n_dofs; ++i)
                  cell.values[i] = data_of_process[k++];

                const unsigned int n_points = static_cast<unsigned int>(data_of_process[k++]);
                for (unsigned int q = 0; q < n_points; ++q)
                  {
                    dealii::Point<dim> point;
                    for (unsigned int d = 0; d < dim; ++d)
                      point[d] = data_of_process[k++];
                    cell.interface_points.push_back(point);
                    entries.emplace_back(point, cells.size());
                  }
                // bounding sphere of the cell
                dealii::Point<dim> unit_center;
                for (unsigned int d = 0; d < dim; ++d)
                  unit_center[d] = 0.5;
                const dealii::Point<dim> center = cell.map.to_real(unit_center);
                number                   radius = 0.;
                for (unsigned int v = 0; v < (1U << dim); ++v)
                  {
                    dealii::Point<dim> unit_vertex;
                    for (unsigned int d = 0; d < dim; ++d)
                      unit_vertex[d] = (v >> d) & 1U;
                    radius =
                      std::max<number>(radius, center.distance(cell.map.to_real(unit_vertex)));
                  }
                bounding_spheres.emplace_back(center, radius);

                cells.emplace_back(std::move(cell));
              }
          }

        n_entries = entries.size();
        if (not entries.empty())
          tree = dealii::pack_rtree(entries);

        return cells.size();
      }

      bool
      empty() const
      {
        return n_entries == 0;
      }

      /**
       * Distance of @p x to the discrete interface: minimum of the distances to the zero level
       * sets of the cells of the nearest points of the interface (closest-point search on the
       * polynomials). Infinite, if the interface is empty.
       */
      number
      distance(const TensorProductBasis<dim> &basis, const dealii::Point<dim> &x) const
      {
        if (empty())
          return std::numeric_limits<number>::infinity();

        nearest_points.clear();
        tree.query(boost::geometry::index::nearest(x, n_nearest_points),
                   std::back_inserter(nearest_points));

        number min_distance = std::numeric_limits<number>::infinity();
        candidates.clear();
        for (const auto &[point, index] : nearest_points)
          {
            // every point of the interface is an upper bound of the distance
            min_distance = std::min<number>(min_distance, x.distance(point));
            candidates.emplace_back(x.distance(bounding_spheres[index].first) -
                                      bounding_spheres[index].second,
                                    index);
          }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

        // closest-point search in the candidate cells, ordered by the lower bound of the distance
        // to the cell (cells farther away than the current distance are skipped)
        for (const auto &[lower_bound, c] : candidates)
          {
            if (lower_bound >= min_distance)
              break;
            const auto [y, distance, n_iterations] = search_closest_point(basis, cells[c], x);
            (void)y;
            max_n_iterations = std::max(max_n_iterations, n_iterations);
            min_distance     = std::min(min_distance, distance);
          }

        return min_distance;
      }

      unsigned int
      get_max_n_iterations() const
      {
        return max_n_iterations;
      }

    private:
      const unsigned int n_dofs;
      /// number of nearest points of the interface, whose cells are candidates of the search
      const unsigned int n_nearest_points;

      unsigned int        n_local_cells = 0;
      std::vector<double> local_cell_data;

      std::vector<CutCellData<dim, number>> cells;
      /// center and radius of the bounding sphere of each cell
      std::vector<std::pair<dealii::Point<dim>, number>> bounding_spheres;
      std::size_t                                        n_entries = 0;

      dealii::RTree<std::pair<dealii::Point<dim>, unsigned int>> tree;

      mutable std::vector<std::pair<dealii::Point<dim>, unsigned int>> nearest_points;
      mutable std::vector<std::pair<number, unsigned int>>             candidates;
      mutable unsigned int                                             max_n_iterations = 0;
    };

    /**
     * Data of a locally owned cell of the band: affine map, size, evaluation points (quadrature
     * points of the projection, followed by the quadrature points of the zero level set of the
     * cell before the reconstruction), the weights of the latter (physical length) and the
     * reconstructed signed distance at the quadrature points of the projection.
     */
    template <int dim, typename number>
    struct LocalCell
    {
      typename dealii::DoFHandler<dim>::active_cell_iterator cell;
      AffineCellMap<dim>                                     map;
      number                                                 h;
      std::vector<dealii::Point<dim>>                        unit_points;
      std::vector<number>                                    surface_JxW;
      std::vector<number>                                    distance;
    };

  } // namespace

  template <int dim, typename number>
  NarrowBandGeometricReconstruction<dim, number>::NarrowBandGeometricReconstruction(
    const typename NarrowBandData<number>::GeometricReconstruction &data,
    const dealii::ConditionalOStream                               &pcout)
    : data(data)
    , pcout(pcout)
  {}

  template <int dim, typename number>
  void
  NarrowBandGeometricReconstruction<dim, number>::reconstruct(
    const dealii::DoFHandler<dim> &dof_handler,
    VectorType                    &level_set) const
  {
    using namespace NarrowBand;

    const auto &fe_collection = dof_handler.get_fe_collection();
    AssertThrow(dof_handler.has_hp_capabilities() and fe_collection.size() > ActiveFEIndex::cut and
                  fe_collection[ActiveFEIndex::cut].n_dofs_per_cell() > 0,
                dealii::ExcMessage("The geometric reconstruction requires the band DoFHandler of "
                                   "the narrow-band level set."));
    AssertThrow(not dof_handler.get_triangulation().has_hanging_nodes(),
                dealii::ExcMessage("The narrow-band level set does not support hanging nodes."));

    const auto        &fe        = fe_collection[ActiveFEIndex::cut];
    const unsigned int fe_degree = fe.degree;
    const unsigned int n_dofs    = fe.n_dofs_per_cell();
    for (unsigned int i = 0; i < fe_collection.size(); ++i)
      AssertThrow(fe_collection[i].n_dofs_per_cell() == 0 or
                    fe_collection[i].n_dofs_per_cell() == n_dofs,
                  dealii::ExcMessage("The geometric reconstruction requires the same element on "
                                     "all cells of the band."));

    const TensorProductBasis<dim> basis(fe);
    const MPI_Comm                mpi_comm = dof_handler.get_mpi_communicator();

    // value of the polynomial of a cell at a unit point
    const auto evaluate_unit = [&](const dealii::Vector<number> &values,
                                   const dealii::Point<dim>     &unit_point) {
      number                         value = 0.;
      dealii::Tensor<1, dim, number> gradient;
      basis.evaluate(values, unit_point, value, gradient, nullptr);
      return value;
    };

    const auto sign = [](const number value) -> number {
      return value > 0. ? 1. : (value < 0. ? -1. : 0.);
    };

    // projection: Gauss-Lobatto quadrature with p+2 points (exact for the mass matrix; the points
    // include the vertices and points of the faces, at which the sign of the projection is
    // checked), mass matrix of the reference cell
    const dealii::QGaussLobatto<dim> quadrature(fe_degree + 2);
    const unsigned int               n_q = quadrature.size();
    dealii::FullMatrix<double>       shape_values(n_q, n_dofs);
    for (unsigned int q = 0; q < n_q; ++q)
      for (unsigned int i = 0; i < n_dofs; ++i)
        shape_values(q, i) = fe.shape_value(i, quadrature.point(q));

    dealii::FullMatrix<double> mass_matrix(n_dofs, n_dofs);
    for (unsigned int q = 0; q < n_q; ++q)
      for (unsigned int i = 0; i < n_dofs; ++i)
        for (unsigned int j = 0; j < n_dofs; ++j)
          mass_matrix(i, j) += quadrature.weight(q) * shape_values(q, i) * shape_values(q, j);
    dealii::FullMatrix<double> inverse_mass_matrix(n_dofs, n_dofs);
    inverse_mass_matrix.invert(mass_matrix);

    // number of points per direction of the quadrature of the discrete interface of the level set
    // (points of the distance computation and of the penalty term)
    const unsigned int n_pinned_points_1d = 2 * (fe_degree + 1);

    const dealii::IndexSet locally_relevant_dofs =
      dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);

    // local cells (locally owned cells of the band): quadrature points of the projection
    std::vector<LocalCell<dim, number>> local_cells;
    std::vector<int> local_index(dof_handler.get_triangulation().n_active_cells(), -1);
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
        {
          local_index[cell->active_cell_index()] = local_cells.size();
          LocalCell<dim, number> local_cell{
            cell, AffineCellMap<dim>(cell), cell->minimum_vertex_distance(), {}, {}, {}};
          local_cell.unit_points = quadrature.get_points();
          local_cells.emplace_back(std::move(local_cell));
        }

    // Discrete interface of the level set phi of the band (with ghost values): zero level sets of
    // the locally owned cells. The quadrature points of the interface are also stored as
    // evaluation points of the local cells (penalty term of the projection).
    const auto collect_interface = [&](const VectorType               &phi,
                                       DiscreteInterface<dim, number> &interface) {
      const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(n_pinned_points_1d)};
      dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                                 dof_handler,
                                                                                 phi);
      dealii::Vector<number>                                values(n_dofs);
      std::vector<dealii::Point<dim>>                       points;

      for (const auto &cell : dof_handler.active_cell_iterators())
        {
          if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
            continue;

          const AffineCellMap<dim> map(cell);
          cell->get_dof_values(phi, values);

          quadrature_generator.generate(cell);
          const auto &surface_quadrature = quadrature_generator.get_surface_quadrature();
          points.clear();
          for (const auto &unit_point : surface_quadrature.get_points())
            points.push_back(map.to_real(unit_point));
          if (not points.empty())
            interface.add_cell(map, values, points);

          if (local_index[cell->active_cell_index()] >= 0)
            {
              auto &local_cell = local_cells[local_index[cell->active_cell_index()]];
              Assert(local_cell.cell == cell, dealii::ExcInternalError());
              const number det = std::abs(dealii::determinant(map.jacobian));
              for (unsigned int q = 0; q < surface_quadrature.size(); ++q)
                {
                  local_cell.unit_points.push_back(surface_quadrature.point(q));
                  local_cell.surface_JxW.push_back(
                    surface_quadrature.weight(q) * det *
                    (map.inverse_jacobian_transposed * surface_quadrature.normal_vector(q)).norm());
                }
            }
        }
    };

    VectorType phi(dof_handler.locally_owned_dofs(), locally_relevant_dofs, mpi_comm);
    phi.copy_locally_owned_data_from(level_set);
    phi.update_ghost_values();

    // distance used if the interface is empty
    const auto cap = [](const number distance, const number h) {
      return std::min<number>(distance, 1e3 * h);
    };

    unsigned int max_n_iterations = 0;

    // 1) signed distance to the discrete interface of the level set
    unsigned int n_interface_cells = 0;
    {
      DiscreteInterface<dim, number> interface(n_dofs,
                                               n_nearest_interface_points<dim>() *
                                                 n_pinned_points_1d / (fe_degree + 1));
      collect_interface(phi, interface);
      n_interface_cells = interface.gather(mpi_comm);

      dealii::Vector<number> values(n_dofs);
      for (auto &local_cell : local_cells)
        {
          local_cell.cell->get_dof_values(phi, values);
          local_cell.distance.resize(n_q);
          for (unsigned int q = 0; q < n_q; ++q)
            local_cell.distance[q] =
              sign(evaluate_unit(values, local_cell.unit_points[q])) *
              cap(interface.distance(basis, local_cell.map.to_real(local_cell.unit_points[q])),
                  local_cell.h);
        }
      max_n_iterations = std::max(max_n_iterations, interface.get_max_n_iterations());
    }

    // 2) cell-wise projection: with the penalty term on the zero level set of the cell (cells
    // with interface) or plain L2 projection (cells without interface)
    const bool had_ghost_values = level_set.has_ghost_elements();
    if (had_ghost_values)
      level_set.zero_out_ghost_values();

    unsigned int n_surface_points = 0, n_limited_cells = 0, n_shifted_cells = 0;
    {
      // Gauss-Lobatto sample points (p+3 per direction) of the sign checks
      const dealii::QGaussLobatto<dim> sample_points(fe_degree + 3);
      dealii::FullMatrix<double>       sample_values(sample_points.size(), n_dofs);
      for (unsigned int q = 0; q < sample_points.size(); ++q)
        for (unsigned int i = 0; i < n_dofs; ++i)
          sample_values(q, i) = fe.shape_value(i, sample_points.point(q));
      const auto evaluate_samples = [&](const dealii::Vector<number> &values,
                                        std::vector<number>          &samples) {
        samples.assign(sample_points.size(), 0.);
        for (unsigned int q = 0; q < sample_points.size(); ++q)
          for (unsigned int i = 0; i < n_dofs; ++i)
            samples[q] += sample_values(q, i) * values[i];
      };

      // margin of the shifted polynomial relative to its undershoot
      constexpr number relative_margin = 0.1;
      // sign check of the cells with interface: only at the sample points with |phi_old| above
      // this fraction of the cell size (away from the interface)
      constexpr number relative_sign_threshold = 0.1;
      // scaling factors of the update in cells, in which the new polynomial changes the sign
      constexpr std::array<number, 4> thetas = {{0.5, 0.25, 0.125, 0.0625}};

      dealii::FullMatrix<double> matrix(n_dofs, n_dofs);
      dealii::Vector<number> rhs(n_dofs), values(n_dofs), old_values(n_dofs), new_values(n_dofs);
      std::vector<number>    surface_shape_values(n_dofs), old_samples, samples;

      for (const auto &local_cell : local_cells)
        {
          const number det = std::abs(dealii::determinant(local_cell.map.jacobian));

          for (unsigned int i = 0; i < n_dofs; ++i)
            for (unsigned int j = 0; j < n_dofs; ++j)
              matrix(i, j) = det * mass_matrix(i, j);

          rhs = 0.;
          for (unsigned int q = 0; q < n_q; ++q)
            for (unsigned int i = 0; i < n_dofs; ++i)
              rhs[i] += det * quadrature.weight(q) * local_cell.distance[q] * shape_values(q, i);

          const bool has_interface = local_cell.unit_points.size() > n_q;

          if (has_interface)
            {
              // penalty term on the quadrature points of the zero level set of the cell
              for (unsigned int k = n_q; k < local_cell.unit_points.size(); ++k)
                {
                  ++n_surface_points;
                  for (unsigned int i = 0; i < n_dofs; ++i)
                    surface_shape_values[i] = fe.shape_value(i, local_cell.unit_points[k]);
                  const number factor =
                    data.penalty * local_cell.h * local_cell.surface_JxW[k - n_q];
                  for (unsigned int i = 0; i < n_dofs; ++i)
                    for (unsigned int j = 0; j < n_dofs; ++j)
                      matrix(i, j) += factor * surface_shape_values[i] * surface_shape_values[j];
                }
              matrix.gauss_jordan();
              matrix.vmult(new_values, rhs);

              // Sign check: the least-squares fit of the distance, which has kinks at its ridges
              // (e.g., in the middle of a thin filament or close to its tip), can change the sign
              // of the polynomial away from the interface. Such a new interface would never be
              // removed again. The update is scaled by the largest theta, for which the signs of
              // the old polynomial are kept at the sample points away from the interface.
              local_cell.cell->get_dof_values(phi, old_values);
              evaluate_samples(old_values, old_samples);
              const number threshold   = relative_sign_threshold * local_cell.h;
              const auto   keeps_signs = [&](const dealii::Vector<number> &candidate) {
                evaluate_samples(candidate, samples);
                for (unsigned int q = 0; q < samples.size(); ++q)
                  if (std::abs(old_samples[q]) > threshold and
                      sign(samples[q]) != sign(old_samples[q]))
                    return false;
                return true;
              };

              values = new_values;
              if (not keeps_signs(values))
                {
                  ++n_limited_cells;
                  bool found = false;
                  for (const number theta : thetas)
                    {
                      for (unsigned int i = 0; i < n_dofs; ++i)
                        values[i] = old_values[i] + theta * (new_values[i] - old_values[i]);
                      if (keeps_signs(values))
                        {
                          found = true;
                          break;
                        }
                    }
                  if (not found)
                    values = old_values;
                }
            }
          else
            {
              inverse_mass_matrix.vmult(values, rhs);
              values /= det;

              // Cells without interface, in which the reconstructed distance has the same sign at
              // all quadrature points: the projection must not change the sign. Its undershoot
              // next to an interface, which touches the cell at a face or a vertex, would create a
              // spurious interface. The polynomial is shifted such that its minimum is a fraction
              // of the undershoot.
              const int side =
                local_cell.distance[0] > 0. ? 1 : (local_cell.distance[0] < 0. ? -1 : 0);
              bool has_one_sign = side != 0;
              for (unsigned int q = 1; q < n_q and has_one_sign; ++q)
                has_one_sign = side * local_cell.distance[q] > 0.;
              if (has_one_sign)
                {
                  evaluate_samples(values, samples);
                  number min_value = std::numeric_limits<number>::max();
                  for (const auto sample : samples)
                    min_value = std::min<number>(min_value, side * sample);
                  if (min_value < 0.)
                    {
                      for (auto &value : values)
                        value -= side * (1. + relative_margin) * min_value;
                      ++n_shifted_cells;
                    }
                }
            }

          local_cell.cell->set_dof_values(values, level_set);
        }
    }

    if (had_ghost_values)
      level_set.update_ghost_values();

    n_surface_points = dealii::Utilities::MPI::sum(n_surface_points, mpi_comm);
    n_limited_cells  = dealii::Utilities::MPI::sum(n_limited_cells, mpi_comm);
    n_shifted_cells  = dealii::Utilities::MPI::sum(n_shifted_cells, mpi_comm);
    max_n_iterations = dealii::Utilities::MPI::max(max_n_iterations, mpi_comm);

    std::ostringstream str;
    str << "geometric reconstruction: " << n_interface_cells << " interface cells, "
        << n_surface_points << " interface points, " << n_limited_cells
        << " cells with sign check, " << n_shifted_cells << " cells shifted, max. "
        << max_n_iterations << " iterations";
    Journal::print_line(pcout, str.str(), "narrow_band");
  }

  template class NarrowBandGeometricReconstruction<1, double>;
  template class NarrowBandGeometricReconstruction<2, double>;
  template class NarrowBandGeometricReconstruction<3, double>;
} // namespace MeltPoolDG::LevelSet

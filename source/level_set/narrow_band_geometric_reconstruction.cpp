#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_q.h>

#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>

#include <deal.II/non_matching/quadrature_generator.h>

#include <deal.II/numerics/rtree.h>

#include <meltpooldg/level_set/narrow_band_closest_point_tools.hpp>
#include <meltpooldg/level_set/narrow_band_geometric_reconstruction.hpp>
#include <meltpooldg/level_set/narrow_band_utilities.hpp>
#include <meltpooldg/utilities/journal.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  using namespace NarrowBand::internal;

  namespace
  {
    /**
     * Discrete interface of a discontinuous level set: the zero level sets of the cells (polynomial
     * and quadrature points of the interface of each cell) and isolated points of the faces, at
     * which the traces of the two adjacent cells have opposite signs. The data of the locally
     * owned cells is collected, gathered from all processes and stored in an R-tree of the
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
       * Add an isolated point of the interface (point of a face with a sign jump).
       */
      void
      add_point(const dealii::Point<dim> &point)
      {
        for (unsigned int d = 0; d < dim; ++d)
          local_point_data.push_back(point[d]);
      }

      /**
       * Gather the data of all processes and build the R-tree. Returns the global number of cells
       * and isolated points.
       */
      std::pair<unsigned int, unsigned int>
      gather(const MPI_Comm mpi_comm)
      {
        std::vector<double> local_data;
        local_data.reserve(local_cell_data.size() + local_point_data.size() + 2);
        local_data.push_back(n_local_cells);
        local_data.insert(local_data.end(), local_cell_data.begin(), local_cell_data.end());
        local_data.push_back(local_point_data.size() / dim);
        local_data.insert(local_data.end(), local_point_data.begin(), local_point_data.end());

        std::vector<std::pair<dealii::Point<dim>, unsigned int>> entries;
        std::vector<dealii::Point<dim>>                          isolated_points;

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

            const unsigned int n_points = static_cast<unsigned int>(data_of_process[k++]);
            for (unsigned int q = 0; q < n_points; ++q)
              {
                dealii::Point<dim> point;
                for (unsigned int d = 0; d < dim; ++d)
                  point[d] = data_of_process[k++];
                isolated_points.push_back(point);
              }
          }

        // isolated points: indices after the cells
        for (const auto &point : isolated_points)
          entries.emplace_back(point, cells.size() + n_isolated_points++);

        n_entries = entries.size();
        if (not entries.empty())
          tree = dealii::pack_rtree(entries);

        return {cells.size(), n_isolated_points};
      }

      bool
      empty() const
      {
        return n_entries == 0;
      }

      /**
       * Distance of @p x to the discrete interface: minimum of the distances to the zero level
       * sets of the cells of the nearest points of the interface (closest-point search on the
       * polynomials) and to the nearest isolated points. Infinite, if the interface is empty.
       */
      number
      distance(const TensorProductBasis<dim> &basis, const dealii::Point<dim> &x) const
      {
        return closest_point(basis, x).first;
      }

      /**
       * Distance of @p x to the discrete interface and the closest point (see distance()). For an
       * empty interface, the distance is infinite and the point is @p x.
       */
      std::pair<number, dealii::Point<dim>>
      closest_point(const TensorProductBasis<dim> &basis, const dealii::Point<dim> &x) const
      {
        if (empty())
          return {std::numeric_limits<number>::infinity(), x};

        nearest_points.clear();
        tree.query(boost::geometry::index::nearest(x, n_nearest_points),
                   std::back_inserter(nearest_points));

        number             min_distance = std::numeric_limits<number>::infinity();
        dealii::Point<dim> min_point    = x;
        candidates.clear();
        for (const auto &[point, index] : nearest_points)
          {
            // every point of the interface is an upper bound of the distance
            if (x.distance(point) < min_distance)
              {
                min_distance = x.distance(point);
                min_point    = point;
              }
            if (index < cells.size())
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
            max_n_iterations                       = std::max(max_n_iterations, n_iterations);
            if (distance < min_distance)
              {
                min_distance = distance;
                min_point    = y;
              }
          }

        return {min_distance, min_point};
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
      std::vector<double> local_point_data;

      std::vector<CutCellData<dim, number>> cells;
      /// center and radius of the bounding sphere of each cell
      std::vector<std::pair<dealii::Point<dim>, number>> bounding_spheres;
      unsigned int                                       n_isolated_points = 0;
      std::size_t                                        n_entries         = 0;

      dealii::RTree<std::pair<dealii::Point<dim>, unsigned int>> tree;

      mutable std::vector<std::pair<dealii::Point<dim>, unsigned int>> nearest_points;
      mutable std::vector<std::pair<number, unsigned int>>             candidates;
      mutable unsigned int                                             max_n_iterations = 0;
    };

    /**
     * Data of a locally owned cell of the band: affine map, size, evaluation points (quadrature
     * points of the projection, followed by the quadrature points of the discrete interface of
     * the level set before the reconstruction) and the reconstructed distance at these points.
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
      std::vector<number>                                    signed_distance;
      /// local thickness of the phase or gap at the points of the discrete interface (smaller
      /// value of both sides; infinite if not estimated)
      std::vector<number> thickness;
    };

    /**
     * Unit points on the faces of the reference cell for the detection of sign jumps between
     * the traces of two cells: tensor product of n Gauss points in each direction of the face.
     */
    template <int dim>
    std::vector<std::vector<dealii::Point<dim>>>
    create_face_points(const unsigned int n)
    {
      const dealii::QGauss<1> quadrature(n);

      unsigned int n_face_points = 1;
      for (unsigned int d = 0; d + 1 < dim; ++d)
        n_face_points *= n;

      std::vector<std::vector<dealii::Point<dim>>> face_points(2 * dim);
      for (unsigned int f = 0; f < 2 * dim; ++f)
        {
          const unsigned int direction = f / 2;
          for (unsigned int q = 0; q < n_face_points; ++q)
            {
              dealii::Point<dim> point;
              point[direction] = f % 2;
              for (unsigned int d = 0, remainder = q; d < dim; ++d)
                if (d != direction)
                  {
                    point[d] = quadrature.point(remainder % n)[0];
                    remainder /= n;
                  }
              face_points[f].push_back(point);
            }
        }
      return face_points;
    }

    /**
     * Statistics of the continuous projection.
     */
    struct ContinuousProjectionStatistics
    {
      unsigned int n_surface_points  = 0;
      unsigned int n_pinned_points   = 0;
      unsigned int n_shifted_cells   = 0;
      unsigned int n_solves          = 0;
      unsigned int n_cg_iterations   = 0;
      unsigned int n_corrected_cells = 0;
      unsigned int n_dofs            = 0;
      unsigned int n_reduced_pins    = 0;
      double       min_pin_weight    = 1.;

      std::string
      to_string() const
      {
        std::ostringstream str;
        str << " (continuous: " << n_dofs << " DoFs, " << n_solves << " solves, " << n_cg_iterations
            << " CG iterations, " << n_corrected_cells << " sign corrections, " << n_reduced_pins
            << " reduced pins)";
        return str.str();
      }
    };

    /**
     * Smooth transition from one (change <= lower r) to zero (change >= upper r).
     */
    template <typename number>
    number
    transition_weight(const number change,
                      const number radius,
                      const number lower,
                      const number upper)
    {
      if (radius <= 0.)
        return 1.;
      const number a = lower * radius, b = upper * radius;
      if (change <= a)
        return 1.;
      if (change >= b)
        return 0.;
      const number s = (change - a) / (b - a);
      return 1. - s * s * (3. - 2. * s);
    }

    /**
     * Continuous projection of the reconstructed distance (step 3 of the reconstruction with
     * NarrowBandReconstructionProjection::continuous): find psi in the continuous space FE_Q(p)
     * on all cells of the band, which minimizes
     *
     * sum_K [ ||psi - t||^2_{Q,K} + gamma h_K sum_s chi_s w_s psi(x_s)^2
     *         + gamma sum_{q in C_K} w_q |J_K| (psi(x_q) - t_q)^2 ],
     *
     * where t is the target distance (smooth transition between the signed and the opened
     * distance), x_s the points of the zero level sets of the cut cells with the transition weight
     * chi_s of the opening and C_K the points of the sign corrections. The sign corrections are
     * added iteratively: in cells, in which the target has a single sign, the polynomial must not
     * change its sign; in all other cells, psi must have the sign of t at the points with
     * |t| > margin h. Remaining violations in cells with a single sign are removed by a shift of
     * the polynomial of the cell after the interpolation into the discontinuous space.
     */
    template <int dim, typename number>
    ContinuousProjectionStatistics
    project_continuous(const dealii::DoFHandler<dim>                                  &dof_handler,
                       const dealii::FiniteElement<dim>                               &fe_dg,
                       const std::vector<LocalCell<dim, number>>                      &local_cells,
                       const dealii::Quadrature<dim>                                  &quadrature,
                       const DiscreteInterface<dim, number>                           &interface,
                       const TensorProductBasis<dim>                                  &basis,
                       const typename NarrowBandData<number>::GeometricReconstruction &data,
                       dealii::LinearAlgebra::distributed::Vector<number>             &level_set)
    {
      using TrilinosVector = dealii::TrilinosWrappers::MPI::Vector;

      ContinuousProjectionStatistics statistics;

      const MPI_Comm     mpi_comm  = dof_handler.get_mpi_communicator();
      const unsigned int fe_degree = fe_dg.degree;
      const unsigned int n_q       = quadrature.size();

      // continuous space: FE_Q on all cells of the band, (non-dominating) FE_Nothing elsewhere
      dealii::hp::FECollection<dim> fe_collection;
      fe_collection.push_back(dealii::FE_Nothing<dim>());
      fe_collection.push_back(dealii::FE_Q<dim>(fe_degree));
      const auto        &fe     = fe_collection[1];
      const unsigned int n_dofs = fe.n_dofs_per_cell();

      dealii::DoFHandler<dim> dof_handler_c0(dof_handler.get_triangulation());
      for (const auto &cell : dof_handler.active_cell_iterators())
        if (cell->is_locally_owned())
          cell->as_dof_handler_iterator(dof_handler_c0)
            ->set_active_fe_index(cell->get_fe().n_dofs_per_cell() > 0 ? 1 : 0);
      dof_handler_c0.distribute_dofs(fe_collection);
      statistics.n_dofs = dof_handler_c0.n_dofs();

      const dealii::IndexSet owned_dofs = dof_handler_c0.locally_owned_dofs();
      const dealii::IndexSet relevant_dofs =
        dealii::DoFTools::extract_locally_relevant_dofs(dof_handler_c0);

      dealii::AffineConstraints<double> constraints(owned_dofs, relevant_dofs);
      constraints.close();

      dealii::DynamicSparsityPattern dsp(relevant_dofs);
      dealii::DoFTools::make_sparsity_pattern(dof_handler_c0, dsp, constraints, false);
      dealii::SparsityTools::distribute_sparsity_pattern(dsp, owned_dofs, mpi_comm, relevant_dofs);
      dealii::TrilinosWrappers::SparseMatrix system_matrix;
      system_matrix.reinit(owned_dofs, owned_dofs, dsp, mpi_comm);

      // shape values and mass matrix of the reference cell
      dealii::FullMatrix<double> shape_values(n_q, n_dofs);
      for (unsigned int q = 0; q < n_q; ++q)
        for (unsigned int i = 0; i < n_dofs; ++i)
          shape_values(q, i) = fe.shape_value(i, quadrature.point(q));
      dealii::FullMatrix<double> mass_matrix(n_dofs, n_dofs);
      for (unsigned int q = 0; q < n_q; ++q)
        for (unsigned int i = 0; i < n_dofs; ++i)
          for (unsigned int j = 0; j < n_dofs; ++j)
            mass_matrix(i, j) += quadrature.weight(q) * shape_values(q, i) * shape_values(q, j);

      // interpolation of the continuous polynomial into the discontinuous element
      AssertThrow(fe_dg.has_support_points(),
                  dealii::ExcMessage("The continuous projection requires an element with "
                                     "support points."));
      const auto &dg_support_points = fe_dg.get_unit_support_points();
      AssertDimension(dg_support_points.size(), fe_dg.n_dofs_per_cell());
      dealii::FullMatrix<double> interpolation(fe_dg.n_dofs_per_cell(), n_dofs);
      for (unsigned int i = 0; i < fe_dg.n_dofs_per_cell(); ++i)
        for (unsigned int j = 0; j < n_dofs; ++j)
          interpolation(i, j) = fe.shape_value(j, dg_support_points[i]);

      // target distance, penalty factors of the interface points and side of the cells
      const unsigned int               n_cells = local_cells.size();
      std::vector<std::vector<number>> targets(n_cells);
      std::vector<std::vector<number>> pin_factors(n_cells);
      std::vector<std::vector<double>> pin_shape_values(n_cells);
      std::vector<int>                 sides(n_cells, 0);
      std::vector<std::vector<bool>>   is_corrected(n_cells, std::vector<bool>(n_q, false));
      std::vector<bool>                has_corrections(n_cells, false);
      std::vector<dealii::types::global_dof_index> dof_indices(n_dofs);

      for (unsigned int c = 0; c < n_cells; ++c)
        {
          const auto  &local_cell = local_cells[c];
          const number radius     = 0.5 * data.thickness * local_cell.h;

          targets[c].resize(n_q);
          for (unsigned int q = 0; q < n_q; ++q)
            {
              const number chi =
                transition_weight(std::abs(local_cell.distance[q] - local_cell.signed_distance[q]),
                                  radius,
                                  data.transition_lower,
                                  data.transition_upper);
              targets[c][q] =
                chi * local_cell.signed_distance[q] + (1. - chi) * local_cell.distance[q];
            }

          for (unsigned int k = n_q;
               k < local_cell.unit_points.size() and not data.consensus_pinning;
               ++k)
            {
              ++statistics.n_surface_points;
              const number chi = transition_weight(std::abs(local_cell.distance[k]),
                                                   radius,
                                                   data.transition_lower,
                                                   data.transition_upper);
              // thickness-dependent pinning: no pinning of features thinner than lower * h, full
              // pinning above upper * h
              const number omega = local_cell.thickness.empty() ?
                                     1. :
                                     1. - transition_weight(local_cell.thickness[k - n_q],
                                                            local_cell.h,
                                                            data.pinning_thickness_lower,
                                                            data.pinning_thickness_upper);
              if (chi * omega <= 0.)
                continue;
              ++statistics.n_pinned_points;
              statistics.min_pin_weight = std::min(statistics.min_pin_weight, omega);
              if (omega < 1.)
                ++statistics.n_reduced_pins;
              pin_factors[c].push_back(data.penalty * local_cell.h *
                                       local_cell.surface_JxW[k - n_q] * chi * omega);
              for (unsigned int i = 0; i < n_dofs; ++i)
                pin_shape_values[c].push_back(fe.shape_value(i, local_cell.unit_points[k]));
            }
        }

      const SignSampler<dim> sign_sampler(fe);
      TrilinosVector         solution(owned_dofs, mpi_comm);
      TrilinosVector         psi(owned_dofs, relevant_dofs, mpi_comm);
      dealii::Vector<number> values(n_dofs);
      std::vector<bool>      is_violated(n_cells, false);

      // Consensus pinning: the zero level sets of the cells of the discontinuous level set may
      // disagree near faces and corners, where pinning a continuous field to all of them creates
      // spurious sign changes. Instead, the target is first projected without penalty, and the
      // points of the zero level set of this continuous field are projected onto the discrete
      // interface (closest point). These points form a single, consistent interface, which is
      // pinned in the second projection, with the weight of the transition of the distance
      // between the two (no pinning where the continuous field deviates from the interface,
      // e.g., at features removed by the opening).
      bool is_first_solve = data.consensus_pinning;

      const auto compute_consensus_pins = [&]() {
        dealii::LinearAlgebra::distributed::Vector<number> psi0(owned_dofs,
                                                                relevant_dofs,
                                                                mpi_comm);
        for (const auto index : owned_dofs)
          psi0[index] = solution[index];
        psi0.update_ghost_values();

        const dealii::hp::QCollection<1> q_collection(dealii::QGauss<1>(2 * (fe_degree + 1)));
        dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                                   dof_handler_c0,
                                                                                   psi0);
        for (unsigned int c = 0; c < n_cells; ++c)
          {
            const auto  &local_cell = local_cells[c];
            const number radius     = 0.5 * std::max<number>(data.thickness, 0.5) * local_cell.h;
            const number det        = std::abs(dealii::determinant(local_cell.map.jacobian));

            quadrature_generator.generate(local_cell.cell->as_dof_handler_iterator(dof_handler_c0));
            const auto &surface_quadrature = quadrature_generator.get_surface_quadrature();
            for (unsigned int k = 0; k < surface_quadrature.size(); ++k)
              {
                ++statistics.n_surface_points;
                const dealii::Point<dim> y = local_cell.map.to_real(surface_quadrature.point(k));
                const auto [distance, closest_point] = interface.closest_point(basis, y);
                const number chi =
                  transition_weight(distance, radius, data.transition_lower, data.transition_upper);
                if (chi <= 0.)
                  continue;
                ++statistics.n_pinned_points;
                const number JxW =
                  surface_quadrature.weight(k) * det *
                  (local_cell.map.inverse_jacobian_transposed * surface_quadrature.normal_vector(k))
                    .norm();
                pin_factors[c].push_back(data.penalty * local_cell.h * JxW * chi);
                const dealii::Point<dim> unit_point = local_cell.map.to_unit(closest_point);
                for (unsigned int i = 0; i < n_dofs; ++i)
                  pin_shape_values[c].push_back(fe.shape_value(i, unit_point));
              }
          }
      };

      const auto compute_sides = [&]() {
        // side of the cells without pinned interface, in which the target has a single sign
        // (cells, which are not cut, and cut cells, whose interface is removed by the opening);
        // the interface of a cut cell may pass between the sampling points
        for (unsigned int c = 0; c < n_cells; ++c)
          {
            int side = targets[c][0] > 0. ? 1 : (targets[c][0] < 0. ? -1 : 0);
            for (unsigned int q = 1; q < n_q and side != 0; ++q)
              if (side * targets[c][q] <= 0.)
                side = 0;
            sides[c] = pin_factors[c].empty() ? side : 0;
          }
      };
      if (not is_first_solve)
        compute_sides();

      for (unsigned int iteration = 0;; ++iteration)
        {
          // assembly
          system_matrix = 0.;
          TrilinosVector rhs(owned_dofs, mpi_comm);

          dealii::FullMatrix<double> cell_matrix(n_dofs, n_dofs);
          dealii::Vector<double>     cell_rhs(n_dofs);
          for (unsigned int c = 0; c < n_cells; ++c)
            {
              const auto  &local_cell = local_cells[c];
              const number det        = std::abs(dealii::determinant(local_cell.map.jacobian));

              for (unsigned int i = 0; i < n_dofs; ++i)
                for (unsigned int j = 0; j < n_dofs; ++j)
                  cell_matrix(i, j) = det * mass_matrix(i, j);
              cell_rhs = 0.;
              for (unsigned int q = 0; q < n_q; ++q)
                {
                  const number factor =
                    det * quadrature.weight(q) * (1. + (is_corrected[c][q] ? data.penalty : 0.));
                  for (unsigned int i = 0; i < n_dofs; ++i)
                    cell_rhs[i] += factor * targets[c][q] * shape_values(q, i);
                  if (is_corrected[c][q])
                    for (unsigned int i = 0; i < n_dofs; ++i)
                      for (unsigned int j = 0; j < n_dofs; ++j)
                        cell_matrix(i, j) += det * quadrature.weight(q) * data.penalty *
                                             shape_values(q, i) * shape_values(q, j);
                }
              for (unsigned int s = 0; s < pin_factors[c].size(); ++s)
                {
                  const double *phi = &pin_shape_values[c][s * n_dofs];
                  for (unsigned int i = 0; i < n_dofs; ++i)
                    for (unsigned int j = 0; j < n_dofs; ++j)
                      cell_matrix(i, j) += pin_factors[c][s] * phi[i] * phi[j];
                }

              local_cell.cell->as_dof_handler_iterator(dof_handler_c0)
                ->get_dof_indices(dof_indices);
              constraints.distribute_local_to_global(
                cell_matrix, cell_rhs, dof_indices, system_matrix, rhs);
            }
          system_matrix.compress(dealii::VectorOperation::add);
          rhs.compress(dealii::VectorOperation::add);

          // solution: CG with Jacobi preconditioner (mass matrix with surface penalty)
          dealii::SolverControl solver_control(
            std::max<unsigned int>(1000, statistics.n_dofs),
            std::max<double>(data.solver_tolerance * rhs.l2_norm(), 1e-300));
          if (data.direct_solver)
            {
              dealii::TrilinosWrappers::SolverDirect direct_solver(solver_control);
              direct_solver.solve(system_matrix, solution, rhs);
            }
          else
            {
              dealii::SolverCG<TrilinosVector>             solver(solver_control);
              dealii::TrilinosWrappers::PreconditionJacobi preconditioner;
              preconditioner.initialize(system_matrix);
              solver.solve(system_matrix, solution, rhs, preconditioner);
            }
          constraints.distribute(solution);
          psi = solution;
          ++statistics.n_solves;
          statistics.n_cg_iterations += solver_control.last_step();

          if (is_first_solve)
            {
              compute_consensus_pins();
              compute_sides();
              is_first_solve = false;
              --iteration;
              continue;
            }

          // sign check
          bool has_new_corrections = false;
          for (unsigned int c = 0; c < n_cells; ++c)
            {
              const auto &local_cell = local_cells[c];
              local_cell.cell->as_dof_handler_iterator(dof_handler_c0)->get_dof_values(psi, values);
              is_violated[c] = false;
              if (sides[c] != 0)
                {
                  if (sign_sampler.min_signed_value(values, sides[c]) < 0.)
                    {
                      is_violated[c] = true;
                      for (unsigned int q = 0; q < n_q; ++q)
                        if (not is_corrected[c][q])
                          {
                            is_corrected[c][q]  = true;
                            has_new_corrections = true;
                          }
                    }
                }
              else
                for (unsigned int q = 0; q < n_q; ++q)
                  {
                    if (std::abs(targets[c][q]) <= data.sign_margin * local_cell.h)
                      continue;
                    number value = 0.;
                    for (unsigned int i = 0; i < n_dofs; ++i)
                      value += shape_values(q, i) * values[i];
                    if (value * targets[c][q] < 0. and not is_corrected[c][q])
                      {
                        is_violated[c]      = true;
                        is_corrected[c][q]  = true;
                        has_new_corrections = true;
                      }
                  }
              if (is_violated[c] and not has_corrections[c])
                {
                  has_corrections[c] = true;
                  ++statistics.n_corrected_cells;
                }
            }

          if (not dealii::Utilities::MPI::logical_or(has_new_corrections, mpi_comm) or
              iteration >= data.max_sign_iterations)
            break;
        }

      // interpolation into the discontinuous space; cells with a single sign of the target, which
      // still change their sign, are shifted (fallback)
      const SignSampler<dim> sign_sampler_dg(fe_dg);
      constexpr number       relative_margin = 0.1;
      dealii::Vector<number> values_dg(fe_dg.n_dofs_per_cell());
      for (unsigned int c = 0; c < n_cells; ++c)
        {
          const auto &local_cell = local_cells[c];
          local_cell.cell->as_dof_handler_iterator(dof_handler_c0)->get_dof_values(psi, values);
          interpolation.vmult(values_dg, values);
          if (sides[c] != 0)
            {
              const number min_value = sign_sampler_dg.min_signed_value(values_dg, sides[c]);
              if (min_value < 0.)
                {
                  for (auto &value : values_dg)
                    value -= sides[c] * (1. + relative_margin) * min_value;
                  ++statistics.n_shifted_cells;
                }
            }
          local_cell.cell->set_dof_values(values_dg, level_set);
        }

      // Note: the numbers of surface points, pinned points and shifted cells are local and summed
      // by the caller.
      statistics.n_corrected_cells =
        dealii::Utilities::MPI::sum(statistics.n_corrected_cells, mpi_comm);
      statistics.n_reduced_pins = dealii::Utilities::MPI::sum(statistics.n_reduced_pins, mpi_comm);

      return statistics;
    }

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

    const bool is_continuous = data.projection == NarrowBandReconstructionProjection::continuous;

    // projection: cell-wise with the Gauss-Lobatto quadrature with p+2 points (exact for the mass
    // matrix; the points include the vertices and points of the faces, at which the sign of the
    // projection is checked); continuous with the iterated Gauss quadrature with p+1 points per
    // subdivision (exact for the mass matrix; finer sampling of the kinks of the distance), mass
    // matrix of the reference cell
    const dealii::Quadrature<dim> quadrature =
      is_continuous ?
        dealii::Quadrature<dim>(
          dealii::QIterated<dim>(dealii::QGauss<1>(fe_degree + 1), data.subdivisions)) :
        dealii::Quadrature<dim>(dealii::QGaussLobatto<dim>(fe_degree + 2));
    const unsigned int         n_q = quadrature.size();
    dealii::FullMatrix<double> shape_values(n_q, n_dofs);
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

    // cell-wise L2 projection of the distance at the quadrature points
    const auto project = [&](const std::vector<number> &distance, dealii::Vector<number> &values) {
      dealii::Vector<number> rhs(n_dofs);
      for (unsigned int q = 0; q < n_q; ++q)
        for (unsigned int i = 0; i < n_dofs; ++i)
          rhs[i] += quadrature.weight(q) * distance[q] * shape_values(q, i);
      inverse_mass_matrix.vmult(values, rhs);
    };

    const auto face_points = create_face_points<dim>(2 * (fe_degree + 1));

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
            cell, AffineCellMap<dim>(cell), cell->minimum_vertex_distance(), {}, {}, {}, {}, {}};
          local_cell.unit_points = quadrature.get_points();
          local_cells.emplace_back(std::move(local_cell));
        }

    // Discrete interface of the level set phi of the band (with ghost values): zero level sets of
    // the locally owned cells and points of the faces with sign jumps. If @p local_cells is given,
    // the quadrature points of the interface are stored as evaluation points of the cells.
    const auto collect_interface = [&](const VectorType                    &phi,
                                       DiscreteInterface<dim, number>      &interface,
                                       std::vector<LocalCell<dim, number>> *local_cells) {
      const dealii::hp::QCollection<1> q_collection(
        dealii::QGauss<1>(local_cells != nullptr ? n_pinned_points_1d : fe_degree + 1));
      dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                                 dof_handler,
                                                                                 phi);
      dealii::Vector<number>                                values(n_dofs);
      dealii::Vector<number>                                neighbor_values(n_dofs);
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

          if (local_cells != nullptr and local_index[cell->active_cell_index()] >= 0)
            {
              auto &local_cell = (*local_cells)[local_index[cell->active_cell_index()]];
              Assert(local_cell.cell == cell, dealii::ExcInternalError());
              const number det = std::abs(dealii::determinant(map.jacobian));

              // pinned points: the zero level set of the cell
              for (unsigned int q = 0; q < surface_quadrature.size(); ++q)
                {
                  local_cell.unit_points.push_back(surface_quadrature.point(q));
                  local_cell.surface_JxW.push_back(
                    surface_quadrature.weight(q) * det *
                    (map.inverse_jacobian_transposed * surface_quadrature.normal_vector(q)).norm());
                }
            }

          // points of the faces, at which the traces of the cell and its neighbor have opposite
          // signs (each face once)
          for (const unsigned int f : cell->face_indices())
            {
              if (cell->at_boundary(f))
                continue;
              const auto neighbor = cell->neighbor(f);
              if (neighbor->is_artificial() or neighbor->get_fe().n_dofs_per_cell() == 0)
                continue;
              if (neighbor->is_locally_owned() ?
                    neighbor->active_cell_index() < cell->active_cell_index() :
                    neighbor->subdomain_id() < cell->subdomain_id())
                continue;

              const AffineCellMap<dim> neighbor_map(neighbor);
              neighbor->get_dof_values(phi, neighbor_values);
              for (const auto &unit_point : face_points[f])
                {
                  const dealii::Point<dim> point = map.to_real(unit_point);
                  const number             value = evaluate_unit(values, unit_point);
                  const number             neighbor_value =
                    evaluate_unit(neighbor_values, neighbor_map.to_unit(point));
                  if (value * neighbor_value < 0.)
                    interface.add_point(point);
                }
            }
        }
    };

    VectorType phi(dof_handler.locally_owned_dofs(), locally_relevant_dofs, mpi_comm);
    phi.copy_locally_owned_data_from(level_set);
    phi.update_ghost_values();

    // distance used if the interface is empty (or a phase has disappeared)
    const auto cap = [](const number distance, const number h) {
      return std::min<number>(distance, 1e3 * h);
    };

    unsigned int max_n_iterations = 0;

    // 1) signed distance to the discrete interface of the level set
    unsigned int n_interface_cells = 0, n_face_points = 0;
    auto         interface_phi = std::make_unique<DiscreteInterface<dim, number>>(
      n_dofs, n_nearest_interface_points<dim>() * n_pinned_points_1d / (fe_degree + 1));
    {
      auto &interface = *interface_phi;
      collect_interface(phi, interface, &local_cells);
      std::tie(n_interface_cells, n_face_points) = interface.gather(mpi_comm);

      dealii::Vector<number> values(n_dofs);
      for (auto &local_cell : local_cells)
        {
          local_cell.cell->get_dof_values(phi, values);
          local_cell.distance.resize(local_cell.unit_points.size());
          for (unsigned int k = 0; k < local_cell.unit_points.size(); ++k)
            local_cell.distance[k] =
              k < n_q ?
                sign(evaluate_unit(values, local_cell.unit_points[k])) *
                  cap(interface.distance(basis, local_cell.map.to_real(local_cell.unit_points[k])),
                      local_cell.h) :
                0.;
        }
      for (auto &local_cell : local_cells)
        local_cell.signed_distance = local_cell.distance;

      // local thickness at the points of the discrete interface (continuous projection with the
      // thickness-dependent pinning): probes x + delta n on both sides along the normal n of the
      // cell polynomial; on a side with a second piece of interface at the distance t (slab of
      // the width t), the distance of the probe is min(delta, t - delta). The first probe, whose
      // distance is clearly smaller than delta, gives the estimate t = delta + dist(probe).
      if (is_continuous and data.pinning_thickness_upper > 0.)
        {
          constexpr number   relative_tolerance_probe = 0.1;
          constexpr unsigned n_probes                 = 6;
          for (auto &local_cell : local_cells)
            {
              local_cell.cell->get_dof_values(phi, values);
              local_cell.thickness.assign(local_cell.unit_points.size() - n_q,
                                          std::numeric_limits<number>::infinity());
              const number delta_max = 0.5 * data.pinning_thickness_upper * local_cell.h;
              for (unsigned int k = n_q; k < local_cell.unit_points.size(); ++k)
                {
                  number                         value = 0.;
                  dealii::Tensor<1, dim, number> unit_gradient;
                  basis.evaluate(values, local_cell.unit_points[k], value, unit_gradient, nullptr);
                  dealii::Tensor<1, dim, number> normal =
                    local_cell.map.inverse_jacobian_transposed * unit_gradient;
                  if (normal.norm() == 0.)
                    continue;
                  normal /= normal.norm();
                  const dealii::Point<dim> x = local_cell.map.to_real(local_cell.unit_points[k]);

                  number thickness = std::numeric_limits<number>::infinity();
                  for (const int side : {1, -1})
                    for (unsigned int i = 1; i <= n_probes; ++i)
                      {
                        const number delta = delta_max * i / n_probes;
                        const number distance =
                          interface.distance(basis, x + side * delta * normal);
                        if (distance < (1. - relative_tolerance_probe) * delta)
                          {
                            thickness = std::min(thickness, delta + distance);
                            break;
                          }
                      }
                  local_cell.thickness[k - n_q] = thickness;
                }
            }
        }

      max_n_iterations = std::max(max_n_iterations, interface.get_max_n_iterations());
    }

    // 2) morphological opening of the positive phase (s = 1) and of the negative phase (s = -1)
    // with the radius r = thickness * h / 2: erosion E = {s d > r} (zero level set of the
    // cell-wise projection of s d - r) and dilation s d = dist_s(x, boundary of E) + r
    if (data.thickness > 0.)
      for (const int s : {1, -1})
        {
          VectorType eroded(dof_handler.locally_owned_dofs(), locally_relevant_dofs, mpi_comm);
          dealii::Vector<number> values(n_dofs);
          for (const auto &local_cell : local_cells)
            {
              std::vector<number> distance(n_q);
              for (unsigned int q = 0; q < n_q; ++q)
                distance[q] = s * local_cell.distance[q];
              project(distance, values);
              const number radius = 0.5 * data.thickness * local_cell.h;
              for (auto &value : values)
                value -= radius;
              local_cell.cell->set_dof_values(values, eroded);
            }
          eroded.update_ghost_values();

          DiscreteInterface<dim, number> interface(n_dofs, n_nearest_interface_points<dim>());
          collect_interface(eroded, interface, nullptr);
          interface.gather(mpi_comm);

          for (auto &local_cell : local_cells)
            {
              local_cell.cell->get_dof_values(eroded, values);
              const number radius = 0.5 * data.thickness * local_cell.h;
              for (unsigned int k = 0; k < local_cell.unit_points.size(); ++k)
                {
                  const dealii::Point<dim> &unit_point = local_cell.unit_points[k];
                  const number              value      = evaluate_unit(values, unit_point);
                  // empty eroded set: the phase disappears
                  const number distance =
                    interface.empty() ?
                      -cap(std::numeric_limits<number>::infinity(), local_cell.h) :
                      sign(value) *
                        cap(interface.distance(basis, local_cell.map.to_real(unit_point)),
                            local_cell.h);
                  local_cell.distance[k] = s * (distance + radius);
                }
            }
          max_n_iterations = std::max(max_n_iterations, interface.get_max_n_iterations());
        }

    // 3) cell-wise projection with the penalty term on the points of the discrete interface,
    // which survive the opening (|d| < r/2 after the opening). The opened distance is only used
    // at the points, at which the opening has changed the signed distance by more than r/2 (thin
    // features, which are removed); elsewhere, the signed distance is projected. Smaller changes
    // (corners rounded by the opening, the undershoot of the projection in the erosion at ridges
    // of the distance) are ignored, such that repeated reconstructions do not erode the interface
    // step by step.
    constexpr number relative_tolerance = 0.5;
    const bool       had_ghost_values   = level_set.has_ghost_elements();
    if (had_ghost_values)
      level_set.zero_out_ghost_values();

    unsigned int n_surface_points = 0, n_pinned_points = 0, n_shifted_cells = 0;
    std::string  continuous_info;
    if (is_continuous)
      {
        const auto statistics = project_continuous(
          dof_handler, fe, local_cells, quadrature, *interface_phi, basis, data, level_set);
        n_surface_points = statistics.n_surface_points;
        n_pinned_points  = statistics.n_pinned_points;
        n_shifted_cells  = statistics.n_shifted_cells;
        continuous_info  = statistics.to_string();
      }
    else
      {
        const SignSampler<dim> sign_sampler(fe);
        // margin of the shifted polynomial relative to its undershoot
        constexpr number relative_margin = 0.1;

        dealii::FullMatrix<double> matrix(n_dofs, n_dofs);
        dealii::Vector<number>     rhs(n_dofs), values(n_dofs);
        std::vector<number>        surface_shape_values(n_dofs);
        std::vector<number>        target(n_q);

        for (const auto &local_cell : local_cells)
          {
            const number det    = std::abs(dealii::determinant(local_cell.map.jacobian));
            const number radius = 0.5 * data.thickness * local_cell.h;

            for (unsigned int i = 0; i < n_dofs; ++i)
              for (unsigned int j = 0; j < n_dofs; ++j)
                matrix(i, j) = det * mass_matrix(i, j);
            for (unsigned int q = 0; q < n_q; ++q)
              target[q] = std::abs(local_cell.distance[q] - local_cell.signed_distance[q]) <=
                              relative_tolerance * radius ?
                            local_cell.signed_distance[q] :
                            local_cell.distance[q];

            rhs = 0.;
            for (unsigned int q = 0; q < n_q; ++q)
              for (unsigned int i = 0; i < n_dofs; ++i)
                rhs[i] += det * quadrature.weight(q) * target[q] * shape_values(q, i);

            bool is_pinned = false;
            for (unsigned int k = n_q; k < local_cell.unit_points.size(); ++k)
              {
                ++n_surface_points;
                if (data.thickness > 0. and
                    std::abs(local_cell.distance[k]) >= relative_tolerance * radius)
                  continue;
                ++n_pinned_points;
                is_pinned = true;
                for (unsigned int i = 0; i < n_dofs; ++i)
                  surface_shape_values[i] = fe.shape_value(i, local_cell.unit_points[k]);
                const number factor = data.penalty * local_cell.h * local_cell.surface_JxW[k - n_q];
                for (unsigned int i = 0; i < n_dofs; ++i)
                  for (unsigned int j = 0; j < n_dofs; ++j)
                    matrix(i, j) += factor * surface_shape_values[i] * surface_shape_values[j];
              }

            if (is_pinned)
              {
                matrix.gauss_jordan();
                matrix.vmult(values, rhs);
              }
            else
              {
                inverse_mass_matrix.vmult(values, rhs);
                values /= det;

                // Cells without remaining interface, in which the reconstructed distance has the
                // same sign at all quadrature points: the projection must not change the sign. Its
                // undershoot next to an interface, which touches the cell at a face or a vertex,
                // would create a spurious interface. The polynomial is shifted such that its
                // minimum is a fraction of the undershoot.
                const int side         = target[0] > 0. ? 1 : (target[0] < 0. ? -1 : 0);
                bool      has_one_sign = side != 0;
                for (unsigned int q = 1; q < n_q and has_one_sign; ++q)
                  has_one_sign = side * target[q] > 0.;
                if (has_one_sign)
                  {
                    const number min_value = sign_sampler.min_signed_value(values, side);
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
    n_pinned_points  = dealii::Utilities::MPI::sum(n_pinned_points, mpi_comm);
    n_shifted_cells  = dealii::Utilities::MPI::sum(n_shifted_cells, mpi_comm);
    max_n_iterations = dealii::Utilities::MPI::max(max_n_iterations, mpi_comm);

    std::ostringstream str;
    str << "geometric reconstruction: " << n_interface_cells << " interface cells, "
        << n_face_points << " face points, " << n_pinned_points << " of " << n_surface_points
        << " interface points kept, " << n_shifted_cells << " cells shifted, max. "
        << max_n_iterations << " iterations" << continuous_info;
    Journal::print_line(pcout, str.str(), "narrow_band");
  }

  template class NarrowBandGeometricReconstruction<1, double>;
  template class NarrowBandGeometricReconstruction<2, double>;
  template class NarrowBandGeometricReconstruction<3, double>;
} // namespace MeltPoolDG::LevelSet

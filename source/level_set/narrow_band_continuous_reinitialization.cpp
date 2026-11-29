#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/vector.h>

#include <deal.II/non_matching/fe_immersed_values.h>
#include <deal.II/non_matching/quadrature_generator.h>

#include <deal.II/numerics/rtree.h>

#include <meltpooldg/level_set/narrow_band_closest_point_tools.hpp>
#include <meltpooldg/level_set/narrow_band_continuous_reinitialization.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace MeltPoolDG::LevelSet
{
  namespace
  {
    /**
     * FE collection with the structure of @p fe_collection_cut: FE_Q for the FE indices with DoFs
     * and a non-dominating FE_Nothing otherwise (no constraints at the faces to other cells).
     */
    template <int dim>
    dealii::hp::FECollection<dim>
    create_fe_collection(const dealii::hp::FECollection<dim> &fe_collection_cut,
                         const unsigned int                   fe_degree)
    {
      dealii::hp::FECollection<dim> fe_collection;
      for (unsigned int i = 0; i < fe_collection_cut.size(); ++i)
        if (fe_collection_cut[i].n_dofs_per_cell() == 0)
          fe_collection.push_back(dealii::FE_Nothing<dim>());
        else
          fe_collection.push_back(dealii::FE_Q<dim>(fe_degree));
      return fe_collection;
    }

    /**
     * Coefficient g(s) = 1/s for s > 1 and g(s) = 2 - s otherwise of the fixed-point iteration
     * (Basting & Kuzmin, 2013).
     */
    inline double
    rhs_coefficient(const double gradient_norm)
    {
      return gradient_norm > 1. ? 1. / gradient_norm : 2. - gradient_norm;
    }

    /**
     * Binomial coefficient.
     */
    inline double
    binomial(const unsigned int n, const unsigned int k)
    {
      double value = 1.;
      for (unsigned int i = 1; i <= k; ++i)
        value = value * (n - k + i) / i;
      return value;
    }

    /**
     * Data of a face of the reference cell for the closed-interface correction.
     */
    struct FaceData
    {
      /// Cell DoFs on the face.
      std::vector<unsigned int> dofs;

      /// Bernstein coefficients of the restriction to the face from the values at the face DoFs
      /// (inverse of the matrix of the tensor-product Bernstein polynomials at the support
      /// points of the face). The coefficient of the multi-index (k_0, ..., k_{d-2}) has the index
      /// sum_e k_e (p+1)^e.
      dealii::FullMatrix<double> bernstein_coefficients;
    };

    /**
     * Face data of the 2 dim faces of the reference cell for the element FE_Q(p): the face of
     * number f lies at x_{f/2} = f%2, its coordinates are the other coordinates of the cell.
     */
    template <int dim>
    std::vector<FaceData>
    create_face_data(const dealii::FE_Q<dim> &fe)
    {
      const unsigned int p              = fe.degree;
      const auto        &support_points = fe.get_unit_support_points();
      constexpr double   tolerance      = 1e-10;

      std::vector<FaceData> face_data(2 * dim);
      for (unsigned int f = 0; f < 2 * dim; ++f)
        {
          const unsigned int direction = f / 2;
          const double       side      = f % 2;
          FaceData          &data      = face_data[f];

          // DoFs on the face and their face coordinates
          std::vector<std::vector<double>> coordinates;
          for (unsigned int i = 0; i < support_points.size(); ++i)
            if (std::abs(support_points[i][direction] - side) < tolerance)
              {
                data.dofs.push_back(i);
                std::vector<double> xi;
                for (unsigned int d = 0; d < dim; ++d)
                  if (d != direction)
                    xi.push_back(support_points[i][d]);
                coordinates.push_back(xi);
              }
          const unsigned int n_face_dofs = data.dofs.size();
          AssertDimension(n_face_dofs, dealii::Utilities::pow(p + 1, dim - 1));

          // matrix of the tensor-product Bernstein polynomials
          // B_k(xi) = prod_e binom(p, k_e) xi_e^k_e (1 - xi_e)^(p - k_e) at the face DoFs
          dealii::FullMatrix<double> bernstein(n_face_dofs, n_face_dofs);
          for (unsigned int j = 0; j < n_face_dofs; ++j)
            for (unsigned int k = 0; k < n_face_dofs; ++k)
              {
                double       value = 1.;
                unsigned int index = k;
                for (unsigned int e = 0; e + 1 < dim; ++e, index /= p + 1)
                  {
                    const unsigned int k_e  = index % (p + 1);
                    const double       xi_e = coordinates[j][e];
                    value *= binomial(p, k_e) * std::pow(xi_e, k_e) * std::pow(1. - xi_e, p - k_e);
                  }
                bernstein(j, k) = value;
              }
          data.bernstein_coefficients = bernstein;
          data.bernstein_coefficients.gauss_jordan();
        }

      return face_data;
    }

    /**
     * Minimum of the tensor-product Bernstein polynomial of degree @p p in @p n_directions
     * variables on [0,1]^n_directions with the coefficients @p coefficients by branch and bound:
     * the polynomial on a patch is a convex combination of its coefficients, i.e., the minimum
     * coefficient is a lower bound and the corner coefficients are values of the polynomial. A
     * patch is discarded, if its lower bound is positive or not below the smallest value found
     * so far (@p upper); otherwise, it is subdivided at the midpoints (de Casteljau algorithm) up
     * to the depth @p max_depth. Returns the smallest lower bound of the remaining patches of the
     * maximum depth (+infinity if the polynomial is positive or all patches are discarded);
     * @p upper is the smallest value found, i.e., the minimum of the polynomial is the minimum of
     * the returned bound and @p upper up to the error of the bound.
     */
    double
    bernstein_minimum_bound(const std::vector<double> &coefficients,
                            const unsigned int         p,
                            const unsigned int         n_directions,
                            const unsigned int         depth,
                            const unsigned int         max_depth,
                            double                    &upper)
    {
      const double min_coefficient = *std::min_element(coefficients.begin(), coefficients.end());
      if (min_coefficient > 0. or min_coefficient >= upper)
        return std::numeric_limits<double>::infinity();

      // values at the corners of the patch (indices with k_e in {0, p} for all directions)
      for (unsigned int corner = 0; corner < (1u << n_directions); ++corner)
        {
          unsigned int index = 0;
          for (unsigned int e = 0, stride = 1; e < n_directions; ++e, stride *= p + 1)
            if (corner & (1u << e))
              index += p * stride;
          upper = std::min(upper, coefficients[index]);
        }

      if (depth == max_depth or n_directions == 0)
        return min_coefficient;

      // subdivision at the midpoint in all directions: 2^n_directions children
      std::vector<std::vector<double>> patches{coefficients};
      std::vector<double>              line(p + 1), left(p + 1), right(p + 1);
      for (unsigned int e = 0, stride = 1; e < n_directions; ++e, stride *= p + 1)
        {
          std::vector<std::vector<double>> split;
          for (const auto &patch : patches)
            {
              std::vector<double> lower(patch.size()), higher(patch.size());
              for (unsigned int start = 0; start < patch.size(); ++start)
                {
                  // first index of a line in direction e
                  if ((start / stride) % (p + 1) != 0)
                    continue;
                  for (unsigned int i = 0; i <= p; ++i)
                    line[i] = patch[start + i * stride];
                  left[0]  = line[0];
                  right[p] = line[p];
                  for (unsigned int r = 1; r <= p; ++r)
                    {
                      for (unsigned int i = 0; i + r <= p; ++i)
                        line[i] = 0.5 * (line[i] + line[i + 1]);
                      left[r]      = line[0];
                      right[p - r] = line[p - r];
                    }
                  for (unsigned int i = 0; i <= p; ++i)
                    {
                      lower[start + i * stride]  = left[i];
                      higher[start + i * stride] = right[i];
                    }
                }
              split.push_back(std::move(lower));
              split.push_back(std::move(higher));
            }
          patches = std::move(split);
        }

      // children in the order of their lower bounds (the most promising first)
      std::sort(patches.begin(), patches.end(), [](const auto &a, const auto &b) {
        return *std::min_element(a.begin(), a.end()) < *std::min_element(b.begin(), b.end());
      });

      double bound = std::numeric_limits<double>::infinity();
      for (const auto &patch : patches)
        bound =
          std::min(bound,
                   bernstein_minimum_bound(patch, p, n_directions, depth + 1, max_depth, upper));
      return bound;
    }
  } // namespace

  template <int dim, typename number>
  NarrowBandContinuousReinitialization<dim, number>::NarrowBandContinuousReinitialization(
    const dealii::Mapping<dim>          &mapping,
    const dealii::Triangulation<dim>    &triangulation,
    const ReinitializationData<number>  &reinit_data,
    const unsigned int                   fe_degree,
    const dealii::hp::FECollection<dim> &fe_collection_cut,
    const dealii::ConditionalOStream    &pcout)
    : mapping(mapping)
    , reinit_data(reinit_data)
    , fe_degree(fe_degree)
    , pcout(pcout)
    , fe(fe_degree)
    , fe_collection(create_fe_collection<dim>(fe_collection_cut, fe_degree))
    , dof_handler(triangulation)
  {}

  template <int dim, typename number>
  void
  NarrowBandContinuousReinitialization<dim, number>::distribute_dofs(
    const dealii::DoFHandler<dim> &dof_handler_cut)
  {
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        cell->set_active_fe_index(
          cell->as_dof_handler_iterator(dof_handler_cut)->active_fe_index());

    dof_handler.distribute_dofs(fe_collection);

    locally_owned_dofs    = dof_handler.locally_owned_dofs();
    locally_relevant_dofs = dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);

    hanging_node_constraints.clear();
    hanging_node_constraints.reinit(locally_owned_dofs, locally_relevant_dofs);
    dealii::DoFTools::make_hanging_node_constraints(dof_handler, hanging_node_constraints);
    hanging_node_constraints.close();

    const MPI_Comm mpi_comm = dof_handler.get_mpi_communicator();
    level_set.reinit(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    prescribed_dofs.reinit(locally_owned_dofs, locally_relevant_dofs, mpi_comm);

    cell_matrices.clear();
    cell_matrices.resize(dof_handler.get_triangulation().n_active_cells());
  }

  template <int dim, typename number>
  void
  NarrowBandContinuousReinitialization<dim, number>::interpolate_from_discontinuous(
    const dealii::DoFHandler<dim> &dof_handler_cut,
    const VectorType              &level_set_dg,
    const std::vector<bool>       *priority_cells)
  {
    const MPI_Comm mpi_comm = dof_handler.get_mpi_communicator();
    VectorType     sum(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    VectorType     count(sum), sum_priority(sum), count_priority(sum);

    dealii::FullMatrix<double>                   interpolation;
    dealii::Vector<double>                       values_dg;
    std::vector<dealii::types::global_dof_index> dof_indices(fe.n_dofs_per_cell());

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        const auto  cell_dg = cell->as_dof_handler_iterator(dof_handler_cut);
        const auto &fe_dg   = cell_dg->get_fe();
        if (interpolation.m() != fe.n_dofs_per_cell() or
            interpolation.n() != fe_dg.n_dofs_per_cell())
          {
            interpolation.reinit(fe.n_dofs_per_cell(), fe_dg.n_dofs_per_cell());
            for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
              for (unsigned int j = 0; j < fe_dg.n_dofs_per_cell(); ++j)
                interpolation(i, j) = fe_dg.shape_value(j, fe.get_unit_support_points()[i]);
          }

        const bool is_priority =
          priority_cells != nullptr and (*priority_cells)[cell->active_cell_index()];

        values_dg.reinit(fe_dg.n_dofs_per_cell());
        cell_dg->get_dof_values(level_set_dg, values_dg);
        cell->get_dof_indices(dof_indices);
        for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
          {
            double value = 0.;
            for (unsigned int j = 0; j < fe_dg.n_dofs_per_cell(); ++j)
              value += interpolation(i, j) * values_dg[j];
            (is_priority ? sum_priority : sum)(dof_indices[i]) += value;
            (is_priority ? count_priority : count)(dof_indices[i]) += 1.;
          }
      }

    sum.compress(dealii::VectorOperation::add);
    count.compress(dealii::VectorOperation::add);
    sum_priority.compress(dealii::VectorOperation::add);
    count_priority.compress(dealii::VectorOperation::add);

    level_set.zero_out_ghost_values();
    for (const auto i : locally_owned_dofs)
      level_set(i) = count_priority(i) > 0. ? sum_priority(i) / count_priority(i) :
                     count(i) > 0.          ? sum(i) / count(i) :
                                              0.;
    level_set.update_ghost_values();
  }

  template <int dim, typename number>
  void
  NarrowBandContinuousReinitialization<dim, number>::interpolate_to_discontinuous(
    const dealii::DoFHandler<dim> &dof_handler_cut,
    VectorType                    &level_set_dg) const
  {
    dealii::FullMatrix<double> interpolation;
    dealii::Vector<double>     values, values_dg;

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        const auto  cell_dg = cell->as_dof_handler_iterator(dof_handler_cut);
        const auto &fe_dg   = cell_dg->get_fe();
        if (interpolation.m() != fe_dg.n_dofs_per_cell() or
            interpolation.n() != fe.n_dofs_per_cell())
          {
            interpolation.reinit(fe_dg.n_dofs_per_cell(), fe.n_dofs_per_cell());
            for (unsigned int i = 0; i < fe_dg.n_dofs_per_cell(); ++i)
              for (unsigned int j = 0; j < fe.n_dofs_per_cell(); ++j)
                interpolation(i, j) = fe.shape_value(j, fe_dg.get_unit_support_points()[i]);
          }

        values.reinit(fe.n_dofs_per_cell());
        cell->get_dof_values(level_set, values);
        values_dg.reinit(fe_dg.n_dofs_per_cell());
        interpolation.vmult(values_dg, values);
        cell_dg->set_dof_values(values_dg, level_set_dg);
      }
  }

  template <int dim, typename number>
  void
  NarrowBandContinuousReinitialization<dim, number>::mark_dofs(const std::vector<bool> &cells,
                                                               VectorType              &mask) const
  {
    mask.reinit(locally_owned_dofs, locally_relevant_dofs, dof_handler.get_mpi_communicator());
    std::vector<dealii::types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0 and
          cells[cell->active_cell_index()])
        {
          cell->get_dof_indices(dof_indices);
          for (const auto i : dof_indices)
            mask(i) = 1.;
        }
    mask.compress(dealii::VectorOperation::add);
    for (const auto i : locally_owned_dofs)
      mask(i) = mask(i) > 0. ? 1. : 0.;
    mask.update_ghost_values();
  }

  template <int dim, typename number>
  typename NarrowBandInterfacePoints<dim, number>::ProjectionStatistics
  NarrowBandContinuousReinitialization<dim, number>::project_subcell_distance(
    const NarrowBandInterfacePoints<dim, number> &interface_points,
    const dealii::DoFHandler<dim>                &dof_handler_cut,
    const VectorType                             &level_set_advected_dg,
    const double                                  buffer,
    const unsigned int                            n_subdivisions)
  {
    const MPI_Comm     mpi_comm = dof_handler.get_mpi_communicator();
    const unsigned int n_dofs   = fe.n_dofs_per_cell();

    struct LocalSystem
    {
      dealii::FullMatrix<double>                   matrix;
      dealii::Vector<double>                       rhs;
      std::vector<dealii::types::global_dof_index> dof_indices;
    };
    std::vector<LocalSystem> local_systems;
    std::vector<bool>        is_projected(dof_handler.get_triangulation().n_active_cells(), false);

    dealii::FEValues<dim> fe_values(mapping,
                                    fe,
                                    dealii::QIterated<dim>(dealii::QGauss<1>(fe_degree + 1),
                                                           n_subdivisions),
                                    dealii::update_values | dealii::update_JxW_values);

    const auto statistics = interface_points.for_each_unresolved_cell(
      mapping,
      dof_handler_cut,
      level_set_advected_dg,
      buffer,
      n_subdivisions,
      [&](const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_dg,
          const dealii::FEValues<dim> &,
          const std::vector<double> &distances) {
        const auto cell                         = cell_dg->as_dof_handler_iterator(dof_handler);
        is_projected[cell->active_cell_index()] = true;

        fe_values.reinit(cell);
        AssertDimension(fe_values.n_quadrature_points, distances.size());

        LocalSystem system;
        system.matrix.reinit(n_dofs, n_dofs);
        system.rhs.reinit(n_dofs);
        system.dof_indices.resize(n_dofs);
        for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
          for (unsigned int i = 0; i < n_dofs; ++i)
            {
              const double value_i = fe_values.shape_value(i, q) * fe_values.JxW(q);
              system.rhs[i] += value_i * distances[q];
              for (unsigned int j = 0; j < n_dofs; ++j)
                system.matrix(i, j) += value_i * fe_values.shape_value(j, q);
            }
        cell->get_dof_indices(system.dof_indices);
        local_systems.push_back(std::move(system));
      });

    mark_dofs(is_projected, prescribed_dofs);
    if (statistics.n_cells == 0)
      return statistics;

    // all DoFs outside of the projected region keep their values
    constraints.clear();
    constraints.reinit(locally_owned_dofs, locally_relevant_dofs);
    dealii::DoFTools::make_hanging_node_constraints(dof_handler, constraints);
    for (const auto i : locally_relevant_dofs)
      if (prescribed_dofs(i) == 0. and not constraints.is_constrained(i))
        {
          constraints.add_line(i);
          constraints.set_inhomogeneity(i, level_set(i));
        }
    constraints.close();

    dealii::DynamicSparsityPattern dsp(locally_relevant_dofs);
    dealii::DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, true);
    dealii::SparsityTools::distribute_sparsity_pattern(dsp,
                                                       locally_owned_dofs,
                                                       mpi_comm,
                                                       locally_relevant_dofs);
    system_matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, mpi_comm);

    VectorType rhs(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    for (const auto &system : local_systems)
      constraints.distribute_local_to_global(
        system.matrix, system.rhs, system.dof_indices, system_matrix, rhs);
    system_matrix.compress(dealii::VectorOperation::add);
    rhs.compress(dealii::VectorOperation::add);

    // unit diagonal for the constrained rows without contributions
    for (const auto i : locally_owned_dofs)
      if (constraints.is_constrained(i) and system_matrix.diag_element(i) == 0.)
        system_matrix.set(i, i, 1.);
    system_matrix.compress(dealii::VectorOperation::insert);

    VectorType                             solution(rhs);
    dealii::TrilinosWrappers::SolverDirect solver;
    solver.initialize(system_matrix);
    solver.solve(solution, rhs);
    constraints.distribute(solution);

    level_set.zero_out_ghost_values();
    level_set.copy_locally_owned_data_from(solution);
    level_set.update_ghost_values();

    return statistics;
  }

  template <int dim, typename number>
  void
  NarrowBandContinuousReinitialization<dim, number>::assemble_rhs(const VectorType &phi,
                                                                  VectorType       &rhs) const
  {
    rhs = 0.;

    const unsigned int                           n_dofs = fe.n_dofs_per_cell();
    dealii::FEValues<dim>                        fe_values(mapping,
                                    fe,
                                    dealii::QGauss<dim>(fe_degree + 1),
                                    dealii::update_gradients | dealii::update_JxW_values);
    std::vector<dealii::Tensor<1, dim>>          gradients(fe_values.n_quadrature_points);
    dealii::Vector<double>                       cell_rhs(n_dofs);
    std::vector<dealii::types::global_dof_index> dof_indices(n_dofs);

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        fe_values.reinit(cell);
        fe_values.get_function_gradients(phi, gradients);
        cell_rhs = 0.;
        for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
          {
            const auto flux =
              rhs_coefficient(gradients[q].norm()) * gradients[q] * fe_values.JxW(q);
            for (unsigned int i = 0; i < n_dofs; ++i)
              cell_rhs[i] += flux * fe_values.shape_grad(i, q);
          }

        cell->get_dof_indices(dof_indices);
        constraints.distribute_local_to_global(cell_rhs,
                                               dof_indices,
                                               rhs,
                                               cell_matrices[cell->active_cell_index()]);
      }

    rhs.compress(dealii::VectorOperation::add);
  }

  template <int dim, typename number>
  typename NarrowBandContinuousReinitialization<dim, number>::Statistics
  NarrowBandContinuousReinitialization<dim, number>::reinitialize(
    const SurfaceQuadratureFunction &surface_quadrature_function,
    const bool                       keep_prescribed_dofs)
  {
    const MPI_Comm     mpi_comm = dof_handler.get_mpi_communicator();
    const unsigned int n_dofs   = fe.n_dofs_per_cell();
    const double       penalty  = reinit_data.elliptic.penalty_parameter;
    const auto        &nlsolve  = reinit_data.elliptic.nlsolve;

    Statistics statistics;
    statistics.n_dofs = dof_handler.n_dofs();

    // constraints: prescribed DoFs (subcell distance) keep their values
    constraints.clear();
    constraints.reinit(locally_owned_dofs, locally_relevant_dofs);
    dealii::DoFTools::make_hanging_node_constraints(dof_handler, constraints);
    dealii::types::global_dof_index n_prescribed = 0;
    if (keep_prescribed_dofs)
      for (const auto i : locally_relevant_dofs)
        if (prescribed_dofs(i) > 0. and not constraints.is_constrained(i))
          {
            constraints.add_line(i);
            constraints.set_inhomogeneity(i, level_set(i));
            if (locally_owned_dofs.is_element(i))
              ++n_prescribed;
          }
    constraints.close();
    statistics.n_prescribed_dofs = dealii::Utilities::MPI::sum(n_prescribed, mpi_comm);

    dealii::DynamicSparsityPattern dsp(locally_relevant_dofs);
    dealii::DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, false);
    dealii::SparsityTools::distribute_sparsity_pattern(dsp,
                                                       locally_owned_dofs,
                                                       mpi_comm,
                                                       locally_relevant_dofs);
    system_matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, mpi_comm);

    // matrix (grad phi, grad v) + gamma (phi, v)_Gamma; Gamma: given quadrature (points) or the
    // zero level set of the level set before the reinitialization
    const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(fe_degree + 1)};
    dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                               dof_handler,
                                                                               level_set);
    dealii::FEValues<dim>                                 fe_values(mapping,
                                    fe,
                                    dealii::QGauss<dim>(fe_degree + 1),
                                    dealii::update_gradients | dealii::update_JxW_values);
    std::vector<dealii::types::global_dof_index>          dof_indices(n_dofs);

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        auto &cell_matrix = cell_matrices[cell->active_cell_index()];
        cell_matrix.reinit(n_dofs, n_dofs);

        fe_values.reinit(cell);
        for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
          for (unsigned int i = 0; i < n_dofs; ++i)
            for (unsigned int j = 0; j < n_dofs; ++j)
              cell_matrix(i, j) +=
                fe_values.shape_grad(i, q) * fe_values.shape_grad(j, q) * fe_values.JxW(q);

        dealii::NonMatching::ImmersedSurfaceQuadrature<dim> surface_quadrature;
        if (surface_quadrature_function)
          surface_quadrature = surface_quadrature_function(cell);
        if (surface_quadrature.size() == 0)
          {
            quadrature_generator.generate(cell);
            surface_quadrature = quadrature_generator.get_surface_quadrature();
          }

        if (penalty != 0. and surface_quadrature.size() > 0)
          {
            dealii::NonMatching::FEImmersedSurfaceValues<dim> surface_values(
              mapping, fe, surface_quadrature, dealii::update_values | dealii::update_JxW_values);
            surface_values.reinit(cell);
            for (unsigned int q = 0; q < surface_quadrature.size(); ++q)
              for (unsigned int i = 0; i < n_dofs; ++i)
                for (unsigned int j = 0; j < n_dofs; ++j)
                  cell_matrix(i, j) += penalty * surface_values.shape_value(i, q) *
                                       surface_values.shape_value(j, q) * surface_values.JxW(q);
          }

        cell->get_dof_indices(dof_indices);
        constraints.distribute_local_to_global(cell_matrix, dof_indices, system_matrix);
      }
    system_matrix.compress(dealii::VectorOperation::add);

    // linear solver: direct solver on one process; on several processes, where the direct
    // solver gathers the matrix on one process, the conjugate gradient method with an algebraic
    // multigrid preconditioner (set up once per reinitialization) and a warm start from the
    // current iterate
    const bool use_amg = dealii::Utilities::MPI::n_mpi_processes(mpi_comm) > 1;
    dealii::TrilinosWrappers::SolverDirect    solver;
    dealii::TrilinosWrappers::PreconditionAMG amg;
    if (use_amg)
      {
        dealii::TrilinosWrappers::PreconditionAMG::AdditionalData amg_data;
        amg_data.elliptic              = true;
        amg_data.higher_order_elements = fe_degree > 1;
        amg_data.smoother_sweeps       = 2;
        amg_data.aggregation_threshold = 0.02;
        amg.initialize(system_matrix, amg_data);
      }
    else
      solver.initialize(system_matrix);

    // Fixed-point iteration phi^{k+1} = G(phi^k) (G: solution of the linear system with the
    // right-hand side of phi^k). Convergence: the l2-norms of the change of the solution and of
    // the right-hand side are below the field correction and residual tolerances of the nonlinear
    // solver (after max_nonlinear_iterations iterations, the alternative tolerances for further
    // max_nonlinear_iterations_alt iterations). If the iteration does not converge, the level set
    // before the reinitialization is kept.
    double min_cell_size = std::numeric_limits<double>::max();
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
        min_cell_size = std::min(min_cell_size, cell->minimum_vertex_distance());
    min_cell_size = dealii::Utilities::MPI::min(min_cell_size, mpi_comm);

    VectorType phi(level_set);
    phi.zero_out_ghost_values();
    constraints.distribute(phi);
    phi.update_ghost_values();

    VectorType rhs(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    VectorType rhs_new(rhs), phi_new(rhs), difference(rhs);
    assemble_rhs(phi, rhs);

    const unsigned int max_iterations =
      nlsolve.max_nonlinear_iterations + nlsolve.max_nonlinear_iterations_alt;
    statistics.converged = false;
    for (unsigned int iteration = 0; iteration < max_iterations; ++iteration)
      {
        phi_new.zero_out_ghost_values();
        if (use_amg)
          {
            // warm start from the current iterate
            phi_new.copy_locally_owned_data_from(phi);
            dealii::ReductionControl     control(2000, 1e-14, 1e-10);
            dealii::SolverCG<VectorType> cg(control);
            cg.solve(system_matrix, phi_new, rhs, amg);
          }
        else
          solver.solve(phi_new, rhs);
        constraints.distribute(phi_new);
        phi_new.update_ghost_values();

        assemble_rhs(phi_new, rhs_new);

        difference.zero_out_ghost_values();
        difference.copy_locally_owned_data_from(phi_new);
        difference.add(-1., phi);
        const double update_norm = difference.l2_norm();
        statistics.max_update    = difference.linfty_norm() / min_cell_size;

        difference.copy_locally_owned_data_from(rhs);
        difference.add(-1., rhs_new);
        constraints.set_zero(difference);
        const double residual_norm = difference.l2_norm();

        phi = phi_new;
        phi.update_ghost_values();
        rhs                     = rhs_new;
        statistics.n_iterations = iteration + 1;

        const bool alternative =
          iteration >= static_cast<unsigned int>(nlsolve.max_nonlinear_iterations);
        if (residual_norm <
              (alternative ? nlsolve.residual_tolerance_alt : nlsolve.residual_tolerance) and
            update_norm < (alternative ? nlsolve.field_correction_tolerance_alt :
                                         nlsolve.field_correction_tolerance))
          {
            statistics.converged = true;
            break;
          }
      }

    if (statistics.converged)
      {
        level_set.zero_out_ghost_values();
        level_set.copy_locally_owned_data_from(phi);
        level_set.update_ghost_values();
      }

    return statistics;
  }

  template <int dim, typename number>
  void
  NarrowBandContinuousReinitialization<dim, number>::solve_linear_system(
    VectorType       &solution,
    const VectorType &rhs) const
  {
    const MPI_Comm mpi_comm = dof_handler.get_mpi_communicator();
    if (dealii::Utilities::MPI::n_mpi_processes(mpi_comm) > 1)
      {
        // on several processes, the direct solver would gather the matrix on one process:
        // conjugate gradient method with an algebraic multigrid preconditioner (warm start from
        // the given solution)
        dealii::TrilinosWrappers::PreconditionAMG                 amg;
        dealii::TrilinosWrappers::PreconditionAMG::AdditionalData amg_data;
        amg_data.elliptic              = true;
        amg_data.higher_order_elements = fe_degree > 1;
        amg_data.smoother_sweeps       = 2;
        amg_data.aggregation_threshold = 0.02;
        amg.initialize(system_matrix, amg_data);

        dealii::ReductionControl     control(2000, 1e-20, 1e-12);
        dealii::SolverCG<VectorType> cg(control);
        cg.solve(system_matrix, solution, rhs, amg);
      }
    else
      {
        dealii::TrilinosWrappers::SolverDirect solver;
        solver.initialize(system_matrix);
        solver.solve(solution, rhs);
      }
  }

  template <int dim, typename number>
  typename NarrowBandContinuousReinitialization<dim, number>::GeometricStatistics
  NarrowBandContinuousReinitialization<dim, number>::redistance_geometric(
    const SurfaceQuadratureFunction              &surface_quadrature_function,
    const NarrowBandInterfacePoints<dim, number> *interface_points,
    const dealii::DoFHandler<dim>                &dof_handler_cut,
    const VectorType                             &level_set_advected_dg,
    const double                                  penalty,
    const double                                  sign_margin,
    const double                                  buffer,
    const unsigned int                            n_subdivisions,
    const PenaltyPointCorrection                 &penalty_point_correction,
    const bool                                    correct_target,
    const bool                                    pinning_cell_average,
    const double                                  pinning_min_measure)
  {
    using namespace NarrowBand::internal;

    const MPI_Comm     mpi_comm      = dof_handler.get_mpi_communicator();
    const unsigned int n_dofs        = fe.n_dofs_per_cell();
    const auto        &triangulation = dof_handler.get_triangulation();
    const unsigned int n_cells       = triangulation.n_active_cells();
    constexpr auto     invalid       = dealii::numbers::invalid_unsigned_int;

    GeometricStatistics statistics;
    statistics.n_dofs = dof_handler.n_dofs();

    // evaluated level set (with ghost values)
    VectorType level_set_old(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    level_set_old.copy_locally_owned_data_from(level_set);
    level_set_old.update_ghost_values();

    std::vector<dealii::types::global_dof_index> dof_indices(n_dofs);

    // (1) Data of the closest-point search: the polynomial (in the lexicographic Lagrange basis
    // of FE_DGQ, interpolated exactly from FE_Q) and the quadrature points of the zero level set
    // (starting points of the search) of all locally owned and ghost cells with an interface.
    const dealii::FE_DGQ<dim>     fe_lexicographic(fe_degree);
    const TensorProductBasis<dim> basis(fe_lexicographic);
    dealii::FullMatrix<double>    to_lexicographic(n_dofs, n_dofs);
    for (unsigned int i = 0; i < n_dofs; ++i)
      for (unsigned int j = 0; j < n_dofs; ++j)
        to_lexicographic(i, j) = fe.shape_value(j, fe_lexicographic.get_unit_support_points()[i]);

    std::vector<std::optional<CutCellData<dim, number>>> cell_data(n_cells);
    std::vector<typename dealii::Triangulation<dim>::cell_iterator> cell_iterators(n_cells);
    std::vector<dealii::Point<dim>>                      cell_centers(n_cells);
    std::vector<double>                                  cell_radii(n_cells, 0.);
    {
      // Note: the quadrature generator keeps a pointer to the quadrature collection.
      const dealii::hp::QCollection<1> q_collection{dealii::QGauss<1>(2 * (fe_degree + 1))};
      dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                                 dof_handler,
                                                                                 level_set_old);
      dealii::Vector<double> values(n_dofs), values_lexicographic(n_dofs);
      for (const auto &cell : dof_handler.active_cell_iterators())
        {
          if (cell->is_artificial() or cell->get_fe().n_dofs_per_cell() == 0)
            continue;

          quadrature_generator.generate(cell);
          const auto &quadrature = quadrature_generator.get_surface_quadrature();
          if (quadrature.size() == 0)
            continue;

          const AffineCellMap<dim> map(cell);
          cell->get_dof_values(level_set_old, values);
          to_lexicographic.vmult(values_lexicographic, values);
          std::vector<dealii::Point<dim>> points(quadrature.size());
          for (unsigned int q = 0; q < quadrature.size(); ++q)
            points[q] = map.to_real(quadrature.point(q));

          const unsigned int index = cell->active_cell_index();
          cell_data[index].emplace(
            CutCellData<dim, number>{map, values_lexicographic, std::move(points), false});
          cell_iterators[index] = cell;
          cell_centers[index]   = cell->center();
          for (const unsigned int v : cell->vertex_indices())
            cell_radii[index] =
              std::max(cell_radii[index], cell_centers[index].distance(cell->vertex(v)));
        }
    }

    // candidate cells of the search: cells with an interface within two layers of vertex
    // neighbors (locally owned and ghost cells)
    std::vector<std::vector<unsigned int>> vertex_to_cells(triangulation.n_vertices());
    std::vector<std::vector<unsigned int>> cell_vertices(n_cells);
    for (const auto &cell : triangulation.active_cell_iterators())
      if (not cell->is_artificial())
        for (const unsigned int v : cell->vertex_indices())
          {
            vertex_to_cells[cell->vertex_index(v)].push_back(cell->active_cell_index());
            cell_vertices[cell->active_cell_index()].push_back(cell->vertex_index(v));
          }

    std::vector<unsigned int> visited(n_cells, invalid);
    const auto                collect_candidates = [&](const unsigned int         index,
                                        std::vector<unsigned int> &candidates) {
      candidates.clear();
      std::vector<unsigned int> ring{index};
      visited[index] = index;
      for (unsigned int layer = 0; layer < 2; ++layer)
        {
          std::vector<unsigned int> next;
          for (const unsigned int c : ring)
            for (const unsigned int v : cell_vertices[c])
              for (const unsigned int neighbor : vertex_to_cells[v])
                if (visited[neighbor] != index)
                  {
                    visited[neighbor] = index;
                    next.push_back(neighbor);
                  }
          ring.insert(ring.end(), next.begin(), next.end());
        }
      for (const unsigned int c : ring)
        if (cell_data[c])
          candidates.push_back(c);

      // the nearest cells first (pruning by the lower bound of the distance)
      std::sort(candidates.begin(), candidates.end(), [&](const auto a, const auto b) {
        return cell_centers[a].distance_square(cell_centers[index]) <
               cell_centers[b].distance_square(cell_centers[index]);
      });
    };

    // distance of x to the zero level set of the evaluated level set in the candidate cells
    // (infinity if there is none), the closest point and its cell
    unsigned int max_search_iterations = 0;
    const auto   distance_to_interface = [&](const dealii::Point<dim>        &x,
                                           const std::vector<unsigned int> &candidates) {
      double             distance = std::numeric_limits<double>::infinity();
      dealii::Point<dim> closest;
      unsigned int       closest_cell = invalid;
      for (const unsigned int c : candidates)
        {
          if (x.distance(cell_centers[c]) - cell_radii[c] >= distance)
            continue;
          const auto [y, distance_c, n_iterations] = search_closest_point(basis, *cell_data[c], x);
          if (distance_c < distance)
            {
              distance     = distance_c;
              closest      = y;
              closest_cell = c;
            }
          max_search_iterations = std::max(max_search_iterations, n_iterations);
        }
      return std::make_tuple(distance, closest, closest_cell);
    };

    // exact pinning: shift s of the closest point y on the zero level set of the evaluated level
    // set along the unit normal n = grad phi / |grad phi| onto the corrected interface (zero if
    // the correction fails). The signed distance to the corrected interface is d - s to first
    // order in s, i.e., the target distance is consistent with the corrected points of the
    // penalty term.
    const auto pinning_shift = [&](const dealii::Point<dim> &y, const unsigned int c) {
      const auto [value, gradient] = evaluate(basis, *cell_data[c], y);
      (void)value;
      if (gradient.norm() == 0.)
        return 0.;
      const dealii::Tensor<1, dim> normal = gradient / gradient.norm();
      dealii::Point<dim>           pinned = y;
      if (not penalty_point_correction(cell_iterators[c], pinned, normal))
        return 0.;
      return (pinned - y) * normal;
    };
    double max_target_shift = 0.;

    // (2) unresolved cells: local L2-projection of the subcell distance to the points
    struct LocalSystem
    {
      dealii::FullMatrix<double> matrix;
      dealii::Vector<double>     rhs;
    };
    std::vector<LocalSystem>  subcell_systems;
    std::vector<unsigned int> subcell_index(n_cells, invalid);
    if (interface_points != nullptr)
      {
        dealii::FEValues<dim> fe_values_subcell(
          mapping,
          fe,
          dealii::QIterated<dim>(dealii::QGauss<1>(fe_degree + 1), n_subdivisions),
          dealii::update_values | dealii::update_JxW_values);

        const auto projection_statistics = interface_points->for_each_unresolved_cell(
          mapping,
          dof_handler_cut,
          level_set_advected_dg,
          buffer,
          n_subdivisions,
          [&](const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_dg,
              const dealii::FEValues<dim> &,
              const std::vector<double> &distances) {
            const auto cell = cell_dg->as_dof_handler_iterator(dof_handler);
            fe_values_subcell.reinit(cell);
            AssertDimension(fe_values_subcell.n_quadrature_points, distances.size());

            LocalSystem system;
            system.matrix.reinit(n_dofs, n_dofs);
            system.rhs.reinit(n_dofs);
            for (unsigned int q = 0; q < fe_values_subcell.n_quadrature_points; ++q)
              for (unsigned int i = 0; i < n_dofs; ++i)
                {
                  const double value_i =
                    fe_values_subcell.shape_value(i, q) * fe_values_subcell.JxW(q);
                  system.rhs[i] += value_i * distances[q];
                  for (unsigned int j = 0; j < n_dofs; ++j)
                    system.matrix(i, j) += value_i * fe_values_subcell.shape_value(j, q);
                }
            subcell_index[cell->active_cell_index()] = subcell_systems.size();
            subcell_systems.push_back(std::move(system));
          });
        statistics.n_subcell_cells          = projection_statistics.n_cells;
        statistics.n_rejected_subcell_cells = projection_statistics.n_rejected_cells;
      }

    // (3) Linear system (phi, v) + gamma sum_K h_K (phi, v)_{Q_K} = (d, v)
    constraints.clear();
    constraints.reinit(locally_owned_dofs, locally_relevant_dofs);
    dealii::DoFTools::make_hanging_node_constraints(dof_handler, constraints);
    constraints.close();

    dealii::DynamicSparsityPattern dsp(locally_relevant_dofs);
    dealii::DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, false);
    dealii::SparsityTools::distribute_sparsity_pattern(dsp,
                                                       locally_owned_dofs,
                                                       mpi_comm,
                                                       locally_relevant_dofs);
    system_matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, mpi_comm);
    VectorType rhs(locally_owned_dofs, locally_relevant_dofs, mpi_comm);

    const dealii::QGaussLobatto<dim> quadrature(fe_degree + 2);
    dealii::FEValues<dim>            fe_values(mapping,
                                    fe,
                                    quadrature,
                                    dealii::update_values | dealii::update_quadrature_points |
                                      dealii::update_JxW_values);
    std::vector<double>              values_old(quadrature.size());

    // points of the penalty term (also used for the deviation of the zero level set from them)
    const dealii::hp::QCollection<1> q_collection_penalty{dealii::QGauss<1>(fe_degree + 1)};
    dealii::NonMatching::DiscreteQuadratureGenerator<dim> penalty_generator(q_collection_penalty,
                                                                            dof_handler,
                                                                            level_set_old);
    std::vector<std::pair<typename dealii::DoFHandler<dim>::active_cell_iterator,
                          dealii::NonMatching::ImmersedSurfaceQuadrature<dim>>>
      penalty_quadratures;

    dealii::FullMatrix<double> cell_matrix(n_dofs, n_dofs);
    dealii::Vector<double>     cell_rhs(n_dofs);
    std::vector<unsigned int>  candidates;
    unsigned int               n_cut_cells = 0, n_points_without_interface = 0;
    unsigned int               n_pinned_points = 0, n_unpinned_points = 0, n_grazing_cells = 0;
    double                     max_pinning_shift = 0.;
    double                     min_cell_size = std::numeric_limits<double>::max();

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        ++n_cut_cells;
        const unsigned int index      = cell->active_cell_index();
        const double       h          = cell->minimum_vertex_distance();
        const bool         unresolved = subcell_index[index] != invalid;
        min_cell_size                 = std::min(min_cell_size, h);

        if (unresolved)
          {
            cell_matrix = subcell_systems[subcell_index[index]].matrix;
            cell_rhs    = subcell_systems[subcell_index[index]].rhs;
          }
        else
          {
            // signed distance to the zero level set of the evaluated level set at the
            // Gauss-Lobatto points
            cell_matrix = 0.;
            cell_rhs    = 0.;
            fe_values.reinit(cell);
            fe_values.get_function_values(level_set_old, values_old);
            collect_candidates(index, candidates);

            for (unsigned int q = 0; q < quadrature.size(); ++q)
              {
                const auto [distance, closest, closest_cell] =
                  distance_to_interface(fe_values.quadrature_point(q), candidates);

                double target = values_old[q];
                if (std::isfinite(distance))
                  {
                    target =
                      (values_old[q] > 0. ? 1. : (values_old[q] < 0. ? -1. : 0.)) * distance;
                    if (penalty_point_correction and correct_target)
                      {
                        const double shift = pinning_shift(closest, closest_cell);
                        target -= shift;
                        max_target_shift = std::max(max_target_shift, std::abs(shift) / h);
                      }
                  }
                else
                  ++n_points_without_interface;

                for (unsigned int i = 0; i < n_dofs; ++i)
                  {
                    const double value_i = fe_values.shape_value(i, q) * fe_values.JxW(q);
                    cell_rhs[i] += value_i * target;
                    for (unsigned int j = 0; j < n_dofs; ++j)
                      cell_matrix(i, j) += value_i * fe_values.shape_value(j, q);
                  }
              }
          }

        // interface penalty: usable points or, in resolved cells without points, the Gauss
        // points of the zero level set of the evaluated level set
        dealii::NonMatching::ImmersedSurfaceQuadrature<dim> surface_quadrature;
        if (surface_quadrature_function)
          surface_quadrature = surface_quadrature_function(cell);
        if (surface_quadrature.size() == 0 and not unresolved)
          {
            penalty_generator.generate(cell);
            surface_quadrature = penalty_generator.get_surface_quadrature();

            // exact pinning: correction of the Gauss points of the zero level set of the
            // evaluated level set (weights and normal vectors are kept)
            if (penalty_point_correction and surface_quadrature.size() > 0)
              {
                const AffineCellMap<dim>            map(cell);
                std::vector<dealii::Point<dim>>     points(surface_quadrature.size());
                std::vector<dealii::Tensor<1, dim>> normals(surface_quadrature.size());
                std::vector<double>                 shifts(surface_quadrature.size(), 0.);
                std::vector<bool>                   pinned(surface_quadrature.size(), false);
                double                              shift_sum = 0., weight_sum = 0.;
                for (unsigned int q = 0; q < surface_quadrature.size(); ++q)
                  {
                    points[q]  = map.to_real(surface_quadrature.point(q));
                    normals[q] = map.inverse_jacobian_transposed * surface_quadrature.normal_vector(q);
                    normals[q] /= normals[q].norm();

                    dealii::Point<dim> point = points[q];
                    pinned[q] = penalty_point_correction(cell, point, normals[q]);
                    if (pinned[q])
                      {
                        ++n_pinned_points;
                        shifts[q] = (point - points[q]) * normals[q];
                        shift_sum += surface_quadrature.weight(q) * shifts[q];
                        weight_sum += surface_quadrature.weight(q);
                      }
                    else
                      ++n_unpinned_points;
                  }

                // cell average: only the mean shift of the points of the cell (along the normal
                // vector of each point) is applied
                // cells, which the interface only grazes (measure of the interface in the unit
                // cell below the minimum): no pinning (the exact zero level set may leave such a
                // cell or its normal vector is poorly defined)
                double unit_measure = 0.;
                for (unsigned int q = 0; q < surface_quadrature.size(); ++q)
                  unit_measure += surface_quadrature.weight(q);
                if (unit_measure < pinning_min_measure)
                  {
                    std::fill(shifts.begin(), shifts.end(), 0.);
                    weight_sum = 0.;
                    ++n_grazing_cells;
                  }

                if (pinning_cell_average and weight_sum > 0.)
                  for (unsigned int q = 0; q < shifts.size(); ++q)
                    shifts[q] = shift_sum / weight_sum;

                dealii::NonMatching::ImmersedSurfaceQuadrature<dim> corrected;
                for (unsigned int q = 0; q < surface_quadrature.size(); ++q)
                  {
                    max_pinning_shift = std::max(max_pinning_shift, std::abs(shifts[q]) / h);
                    corrected.push_back(map.to_unit(points[q] + shifts[q] * normals[q]),
                                        surface_quadrature.weight(q),
                                        surface_quadrature.normal_vector(q));
                  }
                surface_quadrature = std::move(corrected);
              }
          }

        if (penalty > 0. and surface_quadrature.size() > 0)
          {
            dealii::NonMatching::FEImmersedSurfaceValues<dim> surface_values(
              mapping, fe, surface_quadrature, dealii::update_values | dealii::update_JxW_values);
            surface_values.reinit(cell);
            for (unsigned int q = 0; q < surface_quadrature.size(); ++q)
              for (unsigned int i = 0; i < n_dofs; ++i)
                for (unsigned int j = 0; j < n_dofs; ++j)
                  cell_matrix(i, j) += penalty * h * surface_values.shape_value(i, q) *
                                       surface_values.shape_value(j, q) * surface_values.JxW(q);
            penalty_quadratures.emplace_back(cell, std::move(surface_quadrature));
          }

        cell->get_dof_indices(dof_indices);
        constraints.distribute_local_to_global(
          cell_matrix, cell_rhs, dof_indices, system_matrix, rhs);
      }
    system_matrix.compress(dealii::VectorOperation::add);
    rhs.compress(dealii::VectorOperation::add);

    VectorType level_set_new(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    level_set_new.copy_locally_owned_data_from(level_set_old);
    solve_linear_system(level_set_new, rhs);
    constraints.distribute(level_set_new);
    level_set_new.update_ghost_values();

    // sample points of the sign check: away from the interface (|phi_old| > c h), the
    // redistanced level set must have the sign of the evaluated level set
    const dealii::QGaussLobatto<dim> sample_quadrature(fe_degree + 3);
    dealii::FullMatrix<double>       sample_values(sample_quadrature.size(), n_dofs);
    for (unsigned int s = 0; s < sample_quadrature.size(); ++s)
      for (unsigned int i = 0; i < n_dofs; ++i)
        sample_values(s, i) = fe.shape_value(i, sample_quadrature.point(s));

    // (4) Sign check and blending: the nodes of violating cells are blended towards the evaluated
    // level set, phi_i = phi_old_i + theta_i (phi_new_i - phi_old_i), with theta_i = 2^-level_i
    // (level_i = max_level: theta_i = 0), until no cell violates the check. A cell with theta = 0
    // at all nodes has the evaluated level set, i.e., the iteration terminates.
    constexpr unsigned int max_level = 5;
    const auto             theta     = [](const double level) {
      return level >= max_level ? 0. : std::pow(0.5, level);
    };

    VectorType levels(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    levels.update_ghost_values();
    VectorType        phi(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    std::vector<bool> is_blended(n_cells, false);

    dealii::Vector<double> cell_old(n_dofs), cell_phi(n_dofs), cell_levels(n_dofs);
    for (unsigned int round = 0;; ++round)
      {
        phi.zero_out_ghost_values();
        for (const auto i : locally_owned_dofs)
          phi(i) = level_set_old(i) + theta(levels(i)) * (level_set_new(i) - level_set_old(i));
        phi.update_ghost_values();

        VectorType   request(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
        unsigned int n_violations = 0;
        for (const auto &cell : dof_handler.active_cell_iterators())
          {
            if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
              continue;

            cell->get_dof_values(level_set_old, cell_old);
            cell->get_dof_values(phi, cell_phi);
            const double margin = sign_margin * cell->minimum_vertex_distance();

            bool violated = false;
            for (unsigned int s = 0; s < sample_quadrature.size() and not violated; ++s)
              {
                double value_old = 0., value = 0.;
                for (unsigned int i = 0; i < n_dofs; ++i)
                  {
                    value_old += sample_values(s, i) * cell_old[i];
                    value += sample_values(s, i) * cell_phi[i];
                  }
                violated = std::abs(value_old) > margin and value_old * value <= 0.;
              }
            if (not violated)
              continue;

            ++n_violations;
            is_blended[cell->active_cell_index()] = true;
            cell->get_dof_values(levels, cell_levels);
            cell->get_dof_indices(dof_indices);
            for (unsigned int i = 0; i < n_dofs; ++i)
              request(dof_indices[i]) =
                std::max<double>(request(dof_indices[i]),
                                 std::min<double>(cell_levels[i] + 1., max_level));
          }

        if (dealii::Utilities::MPI::sum(n_violations, mpi_comm) == 0 or
            round >= 4 * (max_level + 1))
          break;

        request.compress(dealii::VectorOperation::max);
        levels.zero_out_ghost_values();
        for (const auto i : locally_owned_dofs)
          levels(i) = std::max(levels(i), request(i));
        levels.update_ghost_values();
        statistics.n_sign_rounds = round + 1;
      }

    // (5) statistics and result
    double max_change = 0.;
    for (const auto i : locally_owned_dofs)
      max_change = std::max(max_change, std::abs(phi(i) - level_set_old(i)));

    double              max_point_value = 0., max_point_value_evaluated = 0.;
    std::vector<double> point_values, point_values_old;
    for (unsigned int c = 0; c < penalty_quadratures.size(); ++c)
      {
        const auto &[cell, surface_quadrature] = penalty_quadratures[c];
        dealii::NonMatching::FEImmersedSurfaceValues<dim> surface_values(mapping,
                                                                         fe,
                                                                         surface_quadrature,
                                                                         dealii::update_values);
        surface_values.reinit(cell);
        point_values.resize(surface_quadrature.size());
        point_values_old.resize(surface_quadrature.size());
        surface_values.get_function_values(phi, point_values);
        surface_values.get_function_values(level_set_old, point_values_old);
        const double h = cell->minimum_vertex_distance();
        for (unsigned int q = 0; q < point_values.size(); ++q)
          {
            max_point_value = std::max(max_point_value, std::abs(point_values[q]) / h);
            max_point_value_evaluated =
              std::max(max_point_value_evaluated, std::abs(point_values_old[q]) / h);
          }
      }

    min_cell_size      = dealii::Utilities::MPI::min(min_cell_size, mpi_comm);
    statistics.n_cells = dealii::Utilities::MPI::sum(n_cut_cells, mpi_comm);
    statistics.n_points_without_interface =
      dealii::Utilities::MPI::sum(n_points_without_interface, mpi_comm);
    statistics.n_blended_cells = dealii::Utilities::MPI::sum(
      static_cast<unsigned int>(std::count(is_blended.begin(), is_blended.end(), true)), mpi_comm);
    statistics.max_search_iterations = dealii::Utilities::MPI::max(max_search_iterations, mpi_comm);
    statistics.max_change      = dealii::Utilities::MPI::max(max_change, mpi_comm) / min_cell_size;
    statistics.max_point_value = dealii::Utilities::MPI::max(max_point_value, mpi_comm);
    statistics.max_point_value_evaluated =
      dealii::Utilities::MPI::max(max_point_value_evaluated, mpi_comm);
    statistics.n_pinned_points   = dealii::Utilities::MPI::sum(n_pinned_points, mpi_comm);
    statistics.n_unpinned_points = dealii::Utilities::MPI::sum(n_unpinned_points, mpi_comm);
    statistics.n_grazing_cells   = dealii::Utilities::MPI::sum(n_grazing_cells, mpi_comm);
    statistics.max_pinning_shift = dealii::Utilities::MPI::max(
      std::max(max_pinning_shift, max_target_shift), mpi_comm);

    level_set.zero_out_ghost_values();
    level_set.copy_locally_owned_data_from(phi);
    level_set.update_ghost_values();

    blended_cells = is_blended;

    return statistics;
  }

  template <int dim, typename number>
  typename NarrowBandContinuousReinitialization<dim, number>::CorrectionStatistics
  NarrowBandContinuousReinitialization<dim, number>::close_interface(
    const std::vector<int> &cell_signs,
    const double            offset)
  {
    const auto &triangulation = dof_handler.get_triangulation();
    AssertDimension(cell_signs.size(), triangulation.n_active_cells());
    AssertThrow(not triangulation.has_hanging_nodes(),
                dealii::ExcMessage("The closed-interface correction does not support hanging "
                                   "nodes."));

    const MPI_Comm     mpi_comm  = dof_handler.get_mpi_communicator();
    const unsigned int n_dofs    = fe.n_dofs_per_cell();
    const unsigned int p         = fe.degree;
    const auto         face_data = create_face_data<dim>(fe);

    // maximum depth of the subdivision of the Bernstein test (faces: 1D in 2D, 2D in 3D) and
    // tolerance of the minimum relative to the cell size, below which a face is lifted: the
    // interface may touch a face (minimum zero at isolated points, e.g., a circle tangent to a
    // face), which does not open it, while it crosses the face for a negative minimum
    const unsigned int max_depth = 12;
    constexpr double   tolerance = 1e-6;

    CorrectionStatistics statistics;

    // faces between the locally owned cut cells and the cells, which are not cut (with a sign);
    // faces at the boundary of the domain are excluded (the interface may end there)
    struct BoundaryFace
    {
      std::vector<dealii::types::global_dof_index> dof_indices; // cell DoFs
      unsigned int                                 face_no;
      int                                          sign;
      double                                       cell_size;
    };
    std::vector<BoundaryFace> faces;
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        for (const unsigned int f : cell->face_indices())
          {
            if (cell->at_boundary(f) and not cell->has_periodic_neighbor(f))
              continue;

            const auto neighbor =
              cell->at_boundary(f) ? cell->periodic_neighbor(f) : cell->neighbor(f);
            if (neighbor->get_fe().n_dofs_per_cell() > 0)
              continue;

            const int sign = cell_signs[neighbor->active_cell_index()];
            if (sign == 0)
              continue;

            BoundaryFace face{std::vector<dealii::types::global_dof_index>(n_dofs),
                              f,
                              sign,
                              cell->minimum_vertex_distance()};
            cell->get_dof_indices(face.dof_indices);
            faces.push_back(std::move(face));
          }
      }

    // lower bound of the minimum of s phi on a face (+infinity if s phi > 0 on the whole face)
    dealii::Vector<double> face_values, coefficients;
    std::vector<double>    signed_coefficients;
    const auto             minimum_bound = [&](const BoundaryFace &face) {
      const FaceData &data = face_data[face.face_no];
      face_values.reinit(data.dofs.size());
      coefficients.reinit(data.dofs.size());
      for (unsigned int j = 0; j < data.dofs.size(); ++j)
        face_values[j] = level_set(face.dof_indices[data.dofs[j]]);
      data.bernstein_coefficients.vmult(coefficients, face_values);
      signed_coefficients.resize(coefficients.size());
      for (unsigned int k = 0; k < coefficients.size(); ++k)
        signed_coefficients[k] = face.sign * coefficients[k];
      double upper = std::numeric_limits<double>::infinity();
      double bound = bernstein_minimum_bound(signed_coefficients, p, dim - 1, 0, max_depth, upper);
      // patches discarded by the bound are not below the smallest value found
      if (upper <= 0.)
        bound = std::min(bound, upper);
      // touching (minimum zero within the tolerance) is not a violation
      return bound < -tolerance * face.cell_size ? bound : std::numeric_limits<double>::infinity();
    };

    // 1) faces, on which s phi is not positive: lift of all nodal values of the face by
    // (epsilon h - m), where m is the lower bound of the minimum of s phi (the Lagrange basis on
    // the face sums to one, i.e., the face polynomial is shifted uniformly). Nodes shared by
    // several faces receive the maximum lift of these faces in each direction; nodes on faces to
    // neighbor cells of opposite signs are not changed.
    VectorType lift_positive(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    VectorType lift_negative(lift_positive);
    double     max_correction = 0.;
    for (const auto &face : faces)
      {
        const double bound = minimum_bound(face);
        if (bound == std::numeric_limits<double>::infinity())
          continue;

        ++statistics.n_lifted_faces;
        const double lift = offset * face.cell_size - bound;
        max_correction    = std::max(max_correction, lift / face.cell_size);
        for (const unsigned int i : face_data[face.face_no].dofs)
          {
            auto &entry = (face.sign > 0 ? lift_positive : lift_negative)(face.dof_indices[i]);
            entry       = std::max<number>(entry, lift);
          }
      }

    // nodes on faces to neighbor cells of opposite signs
    VectorType positive(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    VectorType negative(locally_owned_dofs, locally_relevant_dofs, mpi_comm);
    for (const auto &face : faces)
      for (const unsigned int i : face_data[face.face_no].dofs)
        (face.sign > 0 ? positive : negative)(face.dof_indices[i]) = 1.;

    lift_positive.compress(dealii::VectorOperation::max);
    lift_negative.compress(dealii::VectorOperation::max);
    positive.compress(dealii::VectorOperation::max);
    negative.compress(dealii::VectorOperation::max);

    level_set.zero_out_ghost_values();
    for (const auto i : locally_owned_dofs)
      {
        if (positive(i) > 0. and negative(i) > 0.)
          {
            ++statistics.n_conflicting_dofs;
            continue;
          }
        level_set(i) += lift_positive(i) - lift_negative(i);
      }
    level_set.update_ghost_values();

    // 2) faces, which are still not closed (only possible at conflicting nodes)
    for (const auto &face : faces)
      if (minimum_bound(face) != std::numeric_limits<double>::infinity())
        ++statistics.n_open_faces;

    statistics.n_faces =
      dealii::Utilities::MPI::sum(static_cast<unsigned int>(faces.size()), mpi_comm);
    statistics.n_lifted_faces = dealii::Utilities::MPI::sum(statistics.n_lifted_faces, mpi_comm);
    statistics.n_conflicting_dofs =
      dealii::Utilities::MPI::sum(statistics.n_conflicting_dofs, mpi_comm);
    statistics.n_open_faces   = dealii::Utilities::MPI::sum(statistics.n_open_faces, mpi_comm);
    statistics.max_correction = dealii::Utilities::MPI::max(max_correction, mpi_comm);

    return statistics;
  }

  template <int dim, typename number>
  std::vector<dealii::CellId>
  NarrowBandContinuousReinitialization<dim, number>::find_cells_behind_open_faces(
    const std::vector<int> &cell_signs) const
  {
    AssertDimension(cell_signs.size(), dof_handler.get_triangulation().n_active_cells());

    const unsigned int p         = fe.degree;
    const auto         face_data = create_face_data<dim>(fe);
    constexpr double   tolerance = 1e-6;

    std::vector<dealii::CellId>                  cells;
    std::vector<dealii::types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
    dealii::Vector<double>                       face_values, coefficients;
    std::vector<double>                          signed_coefficients;
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        cell->get_dof_indices(dof_indices);
        for (const unsigned int f : cell->face_indices())
          {
            if (cell->at_boundary(f) and not cell->has_periodic_neighbor(f))
              continue;

            const auto neighbor =
              cell->at_boundary(f) ? cell->periodic_neighbor(f) : cell->neighbor(f);
            if (neighbor->get_fe().n_dofs_per_cell() > 0)
              continue;

            const int sign = cell_signs[neighbor->active_cell_index()];
            if (sign == 0)
              continue;

            const FaceData &data = face_data[f];
            face_values.reinit(data.dofs.size());
            coefficients.reinit(data.dofs.size());
            for (unsigned int j = 0; j < data.dofs.size(); ++j)
              face_values[j] = level_set(dof_indices[data.dofs[j]]);
            data.bernstein_coefficients.vmult(coefficients, face_values);
            signed_coefficients.resize(coefficients.size());
            for (unsigned int k = 0; k < coefficients.size(); ++k)
              signed_coefficients[k] = sign * coefficients[k];

            double upper = std::numeric_limits<double>::infinity();
            double bound = bernstein_minimum_bound(signed_coefficients, p, dim - 1, 0, 12, upper);
            if (upper <= 0.)
              bound = std::min(bound, upper);
            if (bound < -tolerance * cell->minimum_vertex_distance() and
                std::find(cells.begin(), cells.end(), neighbor->id()) == cells.end())
              cells.push_back(neighbor->id());
          }
      }

    return cells;
  }

  template <int dim, typename number>
  const typename NarrowBandContinuousReinitialization<dim, number>::VectorType &
  NarrowBandContinuousReinitialization<dim, number>::get_level_set() const
  {
    return level_set;
  }

  template <int dim, typename number>
  const std::vector<bool> &
  NarrowBandContinuousReinitialization<dim, number>::get_blended_cells() const
  {
    return blended_cells;
  }

  template class NarrowBandContinuousReinitialization<1, double>;
  template class NarrowBandContinuousReinitialization<2, double>;
  template class NarrowBandContinuousReinitialization<3, double>;
} // namespace MeltPoolDG::LevelSet

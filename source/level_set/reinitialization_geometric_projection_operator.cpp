#include <deal.II/base/vectorization.h>

#include <meltpooldg/level_set/reinitialization_geometric_projection_operator.hpp>

namespace MeltPoolDG::LevelSet
{
  using namespace dealii;

  template <int dim, typename number>
  ReinitializationGeometricProjectionOperator<dim, number>::
    ReinitializationGeometricProjectionOperator(
      const ScratchData<dim, dim, number> &scratch_data_in,
      const unsigned int                   ls_dof_idx_in,
      const unsigned int                   ls_quad_idx_in)
    : scratch_data(scratch_data_in)
    , ls_dof_idx(ls_dof_idx_in)
    , ls_quad_idx(ls_quad_idx_in)
  {
    this->reset_dof_index(ls_dof_idx_in);
  }

  template <int dim, typename number>
  void
  ReinitializationGeometricProjectionOperator<dim, number>::vmult(VectorType       &dst,
                                                                  const VectorType &src) const
  {
    scratch_data.get_matrix_free().template cell_loop<VectorType, VectorType>(
      [&](const auto &matrix_free, auto &dst, const auto &src, auto cell_range) {
        FECellIntegrator<dim, 1, number> phi(matrix_free, ls_dof_idx, ls_quad_idx);
        for (unsigned int cell = cell_range.first; cell < cell_range.second; ++cell)
          {
            phi.reinit(cell);
            phi.gather_evaluate(src, EvaluationFlags::values);
            // apply mass matrix
            for (const unsigned int q : phi.quadrature_point_indices())
              phi.submit_value(phi.get_value(q), q);
            // TODO: penalty term for the interface from the Lagrangian points
            phi.integrate_scatter(EvaluationFlags::values, dst);
          }
      },
      dst,
      src,
      true /*zero out dst*/);
  }

  template <int dim, typename number>
  void
  ReinitializationGeometricProjectionOperator<dim, number>::create_rhs(
    VectorType                            &dst,
    const VectorType                      &level_set,
    const ClosestPointSearch<dim, number> &search) const
  {
    const auto &matrix_free = scratch_data.get_matrix_free();

    dst.zero_out_ghost_values();
    dst = 0.;

    FECellIntegrator<dim, 1, number> phi(matrix_free, ls_dof_idx, ls_quad_idx);
    for (unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
      {
        phi.reinit(cell);
        phi.read_dof_values_plain(level_set);
        phi.evaluate(EvaluationFlags::values);

        const unsigned int n_lanes = matrix_free.n_active_entries_per_cell_batch(cell);
        for (const unsigned int q : phi.quadrature_point_indices())
          {
            const auto points = phi.quadrature_point(q);
            const auto values = phi.get_value(q);

            VectorizedArray<number> signed_distance = 0.;
            for (unsigned int v = 0; v < n_lanes; ++v)
              {
                Point<dim> point;
                for (unsigned int d = 0; d < dim; ++d)
                  point[d] = points[d][v];

                const number distance = search.distance(point);
                signed_distance[v]    = values[v] > 0. ? distance : -distance;
              }
            phi.submit_value(signed_distance, q);
          }

        phi.integrate_scatter(EvaluationFlags::values, dst);
      }

    dst.compress(VectorOperation::add);
  }

  template class ReinitializationGeometricProjectionOperator<1, double>;
  template class ReinitializationGeometricProjectionOperator<2, double>;
  template class ReinitializationGeometricProjectionOperator<3, double>;
} // namespace MeltPoolDG::LevelSet

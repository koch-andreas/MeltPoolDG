#include <deal.II/base/timer.h>

#include <deal.II/numerics/vector_tools_interpolate.h>

#include <meltpooldg/level_set/reinitialization_geometric_projection_operation.hpp>
#include <meltpooldg/linear_algebra/linear_solver.hpp>
#include <meltpooldg/utilities/journal.hpp>
#include <meltpooldg/utilities/scoped_name.hpp>
#include <meltpooldg/utilities/vector_tools.hpp>

namespace MeltPoolDG::LevelSet
{
  using namespace dealii;

  template <int dim, typename number>
  ReinitializationGeometricProjectionOperation<dim, number>::
    ReinitializationGeometricProjectionOperation(
      const ScratchData<dim, dim, number> &scratch_data_in,
      const ReinitializationData<number>  &reinit_data_in,
      const unsigned int                   ls_dof_idx_in,
      const unsigned int                   ls_quad_idx_in)
    : scratch_data(scratch_data_in)
    , reinit_data(reinit_data_in)
    , ls_dof_idx(ls_dof_idx_in)
    , ls_quad_idx(ls_quad_idx_in)
  {}

  template <int dim, typename number>
  void
  ReinitializationGeometricProjectionOperation<dim, number>::reinit()
  {
    scratch_data.initialize_dof_vector(level_set, ls_dof_idx);
    scratch_data.initialize_dof_vector(level_set_old, ls_dof_idx);
    scratch_data.initialize_dof_vector(rhs, ls_dof_idx);

    if (not projection_operator)
      projection_operator =
        std::make_unique<ReinitializationGeometricProjectionOperator<dim, number>>(scratch_data,
                                                                                   ls_dof_idx,
                                                                                   ls_quad_idx);
  }

  template <int dim, typename number>
  void
  ReinitializationGeometricProjectionOperation<dim, number>::set_initial_condition(
    const VectorType &solution_level_set_in)
  {
    level_set.zero_out_ghost_values();
    level_set.copy_locally_owned_data_from(solution_level_set_in);
    scratch_data.get_constraint(ls_dof_idx).distribute(level_set);
    level_set.update_ghost_values();
  }

  template <int dim, typename number>
  void
  ReinitializationGeometricProjectionOperation<dim, number>::set_initial_condition(
    const Function<dim> &initial_field_function)
  {
    level_set.zero_out_ghost_values();
    dealii::VectorTools::interpolate(scratch_data.get_mapping(),
                                     scratch_data.get_dof_handler(ls_dof_idx),
                                     initial_field_function,
                                     level_set);
    scratch_data.get_constraint(ls_dof_idx).distribute(level_set);
    level_set.update_ghost_values();
  }

  template <int dim, typename number>
  void
  ReinitializationGeometricProjectionOperation<dim, number>::solve()
  {
    const ScopedName         scope_n("reinitialization_geometric_projection::solve");
    const TimerOutput::Scope scope_t(scratch_data.get_timer(), scope_n);

    const auto &dof_handler = scratch_data.get_dof_handler(ls_dof_idx);
    const auto &constraints = scratch_data.get_constraint(ls_dof_idx);

    // level set before the reinitialization
    level_set_old.zero_out_ghost_values();
    level_set_old.copy_locally_owned_data_from(level_set);
    level_set_old.update_ghost_values();

    // closest-point search on the zero level set of the level set before the reinitialization;
    // the quadrature points of the zero level set (2(p+1) Gauss points per direction) are the
    // starting points of the search
    const ClosestPointSearch<dim, number> search(dof_handler,
                                                 level_set_old,
                                                 2 * (dof_handler.get_fe().degree + 1));
    if (not search.has_interface())
      {
        Journal::print_line(scratch_data.get_pcout(1),
                            "No zero level set found: reinitialization skipped.",
                            "reinitialization_geometric_projection");
        return;
      }

    // projection of the signed distance
    projection_operator->create_rhs(rhs, level_set_old, search);

    // the level set before the reinitialization is the initial guess
    level_set.zero_out_ghost_values();

    LinearSolver::solve<VectorType, OperatorMatrixFree<dim, number>>(
      *projection_operator,
      level_set,
      rhs,
      reinit_data.linear_solver,
      dealii::PreconditionIdentity(),
      "reinitialization_geometric_projection");

    constraints.distribute(level_set);
    level_set.update_ghost_values();

    print_norm();
  }

  template <int dim, typename number>
  void
  ReinitializationGeometricProjectionOperation<dim, number>::print_norm() const
  {
    Journal::print_formatted_norm<number>(
      scratch_data.get_pcout(1),
      [&]() -> number {
        return VectorTools::compute_norm<dim, number>(level_set,
                                                      scratch_data,
                                                      ls_dof_idx,
                                                      ls_quad_idx);
      },
      "level set",
      "reinitialization_geometric_projection");
  }

  template <int dim, typename number>
  const typename ReinitializationGeometricProjectionOperation<dim, number>::VectorType &
  ReinitializationGeometricProjectionOperation<dim, number>::get_level_set() const
  {
    return level_set;
  }

  template <int dim, typename number>
  typename ReinitializationGeometricProjectionOperation<dim, number>::VectorType &
  ReinitializationGeometricProjectionOperation<dim, number>::get_level_set()
  {
    return level_set;
  }

  template <int dim, typename number>
  void
  ReinitializationGeometricProjectionOperation<dim, number>::attach_vectors(
    std::vector<VectorType *> &vectors)
  {
    level_set.update_ghost_values();
    vectors.push_back(&level_set);
  }

  template <int dim, typename number>
  void
  ReinitializationGeometricProjectionOperation<dim, number>::attach_output_vectors(
    GenericDataOut<dim, number> &data_out) const
  {
    data_out.add_data_vector(scratch_data.get_dof_handler(ls_dof_idx), level_set, "level_set");
  }

  template class ReinitializationGeometricProjectionOperation<1, double>;
  template class ReinitializationGeometricProjectionOperation<2, double>;
  template class ReinitializationGeometricProjectionOperation<3, double>;
} // namespace MeltPoolDG::LevelSet

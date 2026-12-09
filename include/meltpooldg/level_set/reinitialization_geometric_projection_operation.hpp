#pragma once

#include <deal.II/base/function.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <meltpooldg/core/scratch_data.hpp>
#include <meltpooldg/level_set/closest_point_search.hpp>
#include <meltpooldg/level_set/reinitialization_data.hpp>
#include <meltpooldg/level_set/reinitialization_geometric_projection_operator.hpp>
#include <meltpooldg/level_set/reinitialization_operation_base.hpp>
#include <meltpooldg/post_processing/generic_data_out.hpp>

#include <memory>

/**
 * @brief This operation reinitializes a continuous (FE_Q) level-set field to a signed-distance
 * function by a geometric redistancing: the L2 projection of the closest-point signed distance to
 * the zero level set.
 *
 * It is based on the following publications:
 *
 * Saye, R. (2014). High-order methods for computing distances to implicitly defined surfaces.
 * Communications in Applied Mathematics and Computational Science, 9(1), 107-141.
 *
 * Koch, A. A robust and interface-preserving point-enhanced hybrid Eulerian-Lagrangian level set
 * method for sharp interface transport (in preparation).
 */

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Geometric projection reinitialization of a continuous level-set field.
   *
   * Let $\tilde\phi_h$ be the level set before the reinitialization with the zero level set
   * $\tilde\Gamma_h$. The reinitialized level set $\phi_h \in V_h$ is the solution of one linear
   * system,
   *
   * $(\phi_h, v)_\Omega = (d, v)_\Omega \quad \forall v \in V_h$,
   *
   * with the signed distance $d(\boldsymbol{x}) = \mathrm{sign}(\tilde\phi_h(\boldsymbol{x}))
   * \min_K \mathrm{dist}(\boldsymbol{x}, \tilde\Gamma_h \cap K)$ to the zero level set of the
   * polynomials of $\tilde\phi_h$ (see ClosestPointSearch).
   *
   * - The distance is evaluated at the quadrature points of the level set in the matrix-free
   *   object. It only uses the position of $\tilde\Gamma_h$, i.e., it does not depend on
   *   $|\nabla \tilde\phi_h|$.
   * - The system is the mass matrix, i.e., symmetric positive definite and well conditioned. It is
   *   solved matrix-free with the linear solver of the reinitialization without preconditioner
   *   (see ReinitializationGeometricProjectionOperator).
   * - The position of the zero level set is not enforced: the projection shifts it by the
   *   projection error of the signed distance, i.e., repeated reinitializations may accumulate a
   *   drift of the zero level set.
   * - The L2 fit of a distance with kinks (e.g., the medial axis of a thin structure) may change
   *   the sign of the level set away from the interface. This is not checked.
   *
   * There is no pseudo-time and no nonlinear iteration. For a level set, which is already a
   * reinitialized one, the operation reaches a fixed point.
   *
   * @note The closest-point search requires parallelepiped cells. The distance is computed on the
   * whole domain; periodic boundaries are not considered.
   *
   * @tparam dim Dimension of the considered simulation case.
   * @tparam number Floating point format type.
   */
  template <int dim, typename number>
  class ReinitializationGeometricProjectionOperation
    : public ReinitializationOperationBase<dim, number>
  {
  public:
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    /**
     * @brief Constructor.
     *
     * @param scratch_data_in Reference to the used ScratchData object.
     * @param reinit_data_in Reference to the object for reinitialization-specific data.
     * @param ls_dof_idx_in Index of the used dof-handler object in @p scratch_data_in for the
     * level-set.
     * @param ls_quad_idx_in Index of the used quadrature object in @p scratch_data_in.
     */
    ReinitializationGeometricProjectionOperation(
      const ScratchData<dim, dim, number> &scratch_data_in,
      const ReinitializationData<number>  &reinit_data_in,
      const unsigned int                   ls_dof_idx_in,
      const unsigned int                   ls_quad_idx_in);

    /**
     * @brief Perform one reinitialization of the level-set field.
     */
    void
    solve() override;

    /**
     * @brief Resizes the vectors to the size of the underlying DoF handler.
     */
    void
    reinit() override;

    /**
     * @brief Set the level-set field from a vector.
     *
     * @param solution_level_set_in Given DoF vector for the discrete level-set field.
     */
    void
    set_initial_condition(const VectorType &solution_level_set_in) override;

    /**
     * @brief Set the level-set field by interpolation of an analytical function.
     *
     * @param initial_field_function Given analytical function.
     */
    void
    set_initial_condition(const dealii::Function<dim> &initial_field_function) override;

    /**
     * @brief Access the level-set field (const version).
     */
    const VectorType &
    get_level_set() const override;

    /**
     * @brief Access the level-set field (mutable version).
     */
    VectorType &
    get_level_set() override;

    /**
     * @brief Attach the level-set field for the transfer during adaptive mesh refinement.
     *
     * @param vectors Vector of pointers to distributed vectors to be extended.
     */
    void
    attach_vectors(std::vector<VectorType *> &vectors) override;

    /**
     * @brief Attach the level-set field for output.
     *
     * @param data_out Data output object.
     */
    void
    attach_output_vectors(GenericDataOut<dim, number> &data_out) const override;

  private:
    /**
     * @brief Print the norm of the reinitialized level set.
     */
    void
    print_norm() const;

    /// Scratch data object
    const ScratchData<dim, dim, number> &scratch_data;

    /// Container for reinitialization-related data
    const ReinitializationData<number> &reinit_data;

    /// Index of the DoFHandler of the level set in @p scratch_data
    const unsigned int ls_dof_idx;

    /// Index of the quadrature in @p scratch_data
    const unsigned int ls_quad_idx;

    /// Reinitialized level-set field (primary solution vector of this class)
    VectorType level_set;

    /// Level-set field before the reinitialization
    VectorType level_set_old;

    /// Right-hand side of the projection
    VectorType rhs;

    /// Matrix-free operator of the projection
    std::unique_ptr<ReinitializationGeometricProjectionOperator<dim, number>> projection_operator;
  };
} // namespace MeltPoolDG::LevelSet

#pragma once

#include <deal.II/lac/la_parallel_vector.h>

#include <meltpooldg/core/operator_base.hpp>
#include <meltpooldg/core/scratch_data.hpp>
#include <meltpooldg/level_set/closest_point_search.hpp>
#include <meltpooldg/utilities/fe_integrator.hpp>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Matrix-free operator of the geometric projection reinitialization (see
   * ReinitializationGeometricProjectionOperation): the L2 projection
   *
   * $(\phi_h, v)_\Omega = (d, v)_\Omega \quad \forall v \in V_h$
   *
   * of the signed distance $d$ to the zero level set of the level set before the
   * reinitialization. The left-hand side is the mass operator; the right-hand side is evaluated at
   * the quadrature points of the matrix-free object.
   *
   * @tparam dim Dimension of the considered simulation case.
   * @tparam number Floating point format type.
   */
  template <int dim, typename number>
  class ReinitializationGeometricProjectionOperator : public OperatorMatrixFree<dim, number>
  {
    using OperatorMatrixFree<dim, number>::vmult;
    using OperatorMatrixFree<dim, number>::create_rhs;

  public:
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    /**
     * @brief Constructor.
     *
     * @param scratch_data_in Reference to the used ScratchData object.
     * @param ls_dof_idx_in Index of the used dof-handler object in @p scratch_data_in for the
     * level set.
     * @param ls_quad_idx_in Index of the used quadrature object in @p scratch_data_in.
     */
    ReinitializationGeometricProjectionOperator(
      const ScratchData<dim, dim, number> &scratch_data_in,
      const unsigned int                   ls_dof_idx_in,
      const unsigned int                   ls_quad_idx_in);

    /**
     * @brief Apply the mass operator to @p src and store the result in @p dst.
     */
    void
    vmult(VectorType &dst, const VectorType &src) const final;

    /**
     * @brief Compute the right-hand side $(d, v)_\Omega$ of the projection with the signed
     * distance $d(\boldsymbol{x}) = \mathrm{sign}(\tilde\phi_h(\boldsymbol{x}))
     * \mathrm{dist}(\boldsymbol{x}, \tilde\Gamma_h)$. Where no distance is found, $d =
     * \tilde\phi_h$.
     *
     * @param[out] dst Right-hand side vector.
     * @param level_set_old Level set before the reinitialization $\tilde\phi_h$ (with ghost
     * values).
     * @param search Closest-point search on the zero level set $\tilde\Gamma_h$ of
     * @p level_set_old.
     */
    void
    create_rhs(VectorType                            &dst,
               const VectorType                      &level_set_old,
               const ClosestPointSearch<dim, number> &search) const;

  private:
    const ScratchData<dim, dim, number> &scratch_data;

    const unsigned int ls_dof_idx;

    const unsigned int ls_quad_idx;
  };
} // namespace MeltPoolDG::LevelSet

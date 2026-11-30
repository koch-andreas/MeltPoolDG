#pragma once

#include <deal.II/base/conditional_ostream.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <meltpooldg/level_set/narrow_band_data.hpp>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Geometric reconstruction of the level set of the advected narrow band.
   *
   * The level set of all cells of the band (FE_DGQ, band DoFHandler) is replaced by
   * 1. the signed distance $d(x) = \operatorname{sign}(\phi_K(x))\,\operatorname{dist}(x,
   *    \Gamma_h)$ to the discrete interface $\Gamma_h = \bigcup_K \Gamma_K$, $\Gamma_K = \{x \in K
   *    : \phi_K(x) = 0\}$, at the Gauss-Lobatto points ($p+2$ per direction) of the cells, where
   *    the sign is taken from the polynomial $\phi_K$ of the cell itself;
   * 2. the cell-wise projection onto the polynomials. In cells with a zero level set, it
   *    minimizes $\|\phi - d\|_K^2 + \gamma h_K \|\phi\|_{\Gamma_K}^2$ (Gauss-Lobatto quadrature
   *    with $p+2$ points per direction, quadrature points of $\Gamma_K$ with $2(p+1)$ points per
   *    direction), such that the interface stays in place. The least-squares fit of the
   *    distance, which has kinks at its ridges, could change the sign of the polynomial away from
   *    the interface and create a new interface. Therefore, the signs of the new and the old
   *    polynomial are compared at the Gauss-Lobatto sample points ($p+3$ per direction) with
   *    $|\phi_K^{old}| > 0.1 h_K$; if they differ, the cell gets $\phi_K^{old} + \theta
   *    (\phi_K^{new} - \phi_K^{old})$ with the largest $\theta \in \{1/2, 1/4, 1/8, 1/16\}$, for
   *    which the signs are kept, or $\theta = 0$. Cells without zero level set get the $L^2$
   *    projection, which is shifted, if it changes its sign in a cell, in which the distance has
   *    one sign at all quadrature points (undershoot next to an interface, which touches the
   *    cell). No features are removed: the reconstructed level set carries every part of the
   *    interface, which the polynomials represent.
   *
   * The distances are computed by the closest-point search on the polynomials of the cells (see
   * NarrowBand::internal::search_closest_point()); the data of the cells containing the interface
   * is gathered from all processes.
   *
   * @note Parallelepiped cells without hanging nodes.
   */
  template <int dim, typename number>
  class NarrowBandGeometricReconstruction
  {
  public:
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    NarrowBandGeometricReconstruction(
      const typename NarrowBandData<number>::GeometricReconstruction &data,
      const dealii::ConditionalOStream                               &pcout);

    /**
     * Reconstruct the level set @p level_set of all locally owned cells with DoFs of the band
     * DoFHandler @p dof_handler.
     */
    void
    reconstruct(const dealii::DoFHandler<dim> &dof_handler, VectorType &level_set) const;

  private:
    /// Parameters.
    const typename NarrowBandData<number>::GeometricReconstruction &data;

    /// Output stream.
    const dealii::ConditionalOStream pcout;
  };
} // namespace MeltPoolDG::LevelSet

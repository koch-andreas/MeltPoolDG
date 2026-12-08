#pragma once

#include <deal.II/base/conditional_ostream.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping.h>

#include <deal.II/grid/cell_id.h>
#include <deal.II/grid/tria.h>

#include <deal.II/hp/fe_collection.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>

#include <deal.II/non_matching/immersed_surface_quadrature.h>

#include <meltpooldg/level_set/narrow_band_interface_points.hpp>

#include <functional>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Geometric redistancing of the semi-Lagrangian narrow band in the continuous level set
   * space (see redistance_geometric()) and closed-interface correction.
   *
   * The level set on the stored cells is represented by an FE_Q element of degree $p$ (continuous
   * across the faces between stored cells, unconstrained at the faces to all other cells). The
   * discontinuous storage of the narrow band (cut DoFHandler with FE_DGQ) is kept: the
   * semi-Lagrangian step evaluates a single-valued function at the nodes, i.e., it maps a
   * continuous level set to a continuous level set, and the redistancing is computed in the FE_Q
   * space and interpolated back into the FE_DGQ space (exact, since the polynomial spaces of the
   * cells coincide).
   *
   * Closed interface (close_interface()): the zero level set of the cut cells is closed, if the
   * level set does not vanish on the faces between the cut cells and the cells, which are not cut
   * (the interface cannot leave the cut cells there), i.e., if it has the sign $s$ of the
   * neighbor cell on the whole face. For any polynomial degree, this is checked with the
   * Bernstein coefficients of the restriction of the level set to the face (the polynomial is a
   * convex combination of its coefficients), refined by de Casteljau subdivision, which yields a
   * lower bound $m$ of the minimum of $s \phi$ on the face (branch and bound). Only on the faces
   * with $m < -10^{-6} h$ (an interface, which only touches a face, does not open it), all
   * nodal values of the face are shifted by $s (\epsilon h - m)$, i.e., the restriction of the
   * level set to the face is lifted uniformly to the minimum $\epsilon h$. The level set is not
   * changed on faces, on which it has the correct sign, and the change is proportional to the
   * violation. The correction only moves the interface away from the boundary of the cut cells;
   * it is applied after the reinitialization and the subcell distance.
   */
  template <int dim, typename number>
  class NarrowBandContinuousReinitialization
  {
  public:
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;
    using SurfaceQuadratureFunction =
      std::function<dealii::NonMatching::ImmersedSurfaceQuadrature<dim>(
        const typename dealii::Triangulation<dim>::cell_iterator &)>;

    /**
     * @brief Statistics of the closed-interface correction (summed over all processes).
     */
    struct CorrectionStatistics
    {
      /// Number of faces between the cut cells and the cells, which are not cut (excluding the
      /// boundary of the domain and neighbor cells without sign).
      unsigned int n_faces = 0;

      /// Number of faces, on which the level set does not have the sign of the neighbor cell
      /// everywhere (lifted).
      unsigned int n_lifted_faces = 0;

      /// Number of nodes on faces to neighbor cells of opposite signs (unchanged).
      unsigned int n_conflicting_dofs = 0;

      /// Number of faces, on which the level set still does not have the sign of the neighbor
      /// cell after the correction (only possible with conflicting nodes).
      unsigned int n_open_faces = 0;

      /// Maximum change of a nodal value relative to the cell size.
      double max_correction = 0.;
    };

    /**
     * @brief Constructor.
     *
     * @param mapping Mapping.
     * @param triangulation Triangulation.
     * @param fe_degree Polynomial degree.
     * @param fe_collection_cut FE collection of the cut DoFHandler (FE_DGQ for the cut cells,
     * FE_Nothing otherwise).
     * @param pcout Output stream.
     */
    NarrowBandContinuousReinitialization(const dealii::Mapping<dim>          &mapping,
                                         const dealii::Triangulation<dim>    &triangulation,
                                         const unsigned int                   fe_degree,
                                         const dealii::hp::FECollection<dim> &fe_collection_cut,
                                         const dealii::ConditionalOStream    &pcout);

    /**
     * @brief Distribute the DoFs of the continuous level set on the cut cells of
     * @p dof_handler_cut.
     */
    void
    distribute_dofs(const dealii::DoFHandler<dim> &dof_handler_cut);

    /**
     * @brief Set the continuous level set to the nodal values of the discontinuous level set
     * @p level_set_dg (average of the values of the adjacent cut cells at shared nodes). If
     * @p priority_cells is given (indexed by the active cell index), a node shared with a marked
     * cell takes the average of the values of the marked cells only.
     */
    void
    interpolate_from_discontinuous(const dealii::DoFHandler<dim> &dof_handler_cut,
                                   const VectorType              &level_set_dg,
                                   const std::vector<bool>       *priority_cells = nullptr);

    /**
     * @brief Write the continuous level set into the discontinuous level set @p level_set_dg on
     * the locally owned cut cells.
     */
    void
    interpolate_to_discontinuous(const dealii::DoFHandler<dim> &dof_handler_cut,
                                 VectorType                    &level_set_dg) const;

    /**
     * @brief Statistics of the last geometric redistancing (summed over all processes).
     */
    struct GeometricStatistics
    {
      /// Number of DoFs of the continuous level set.
      dealii::types::global_dof_index n_dofs = 0;

      /// Number of cut cells (cells of the projection).
      unsigned int n_cells = 0;

      /// Number of unresolved cells with the subcell distance to the points.
      unsigned int n_subcell_cells = 0;

      /// Number of unresolved cells, which are rejected by the sign check of the subcell distance
      /// (closest-point distance instead).
      unsigned int n_rejected_subcell_cells = 0;

      /// Number of quadrature points without interface within two layers of vertex neighbors
      /// (target: evaluated level set).
      unsigned int n_points_without_interface = 0;

      /// Number of cells, whose nodes are blended towards the evaluated level set (sign check).
      unsigned int n_blended_cells = 0;

      /// Number of rounds of the sign check.
      unsigned int n_sign_rounds = 0;

      /// Maximum number of iterations of the closest-point search.
      unsigned int max_search_iterations = 0;

      /// Maximum change of the nodal values relative to the cell size.
      double max_change = 0.;

      /// Maximum magnitude of the redistanced level set at the points of the penalty term relative
      /// to the cell size (deviation of the zero level set from the points).
      double max_point_value = 0.;

      /// Maximum magnitude of the evaluated level set at the points of the penalty term relative to
      /// the cell size (deviation of the zero level set of the evaluated level set from the points,
      /// before the redistancing).
      double max_point_value_evaluated = 0.;
    };

    /**
     * @brief Geometric redistancing of the continuous level set.
     *
     * On entry, the continuous level set holds the evaluated level set $\tilde\phi_h$ (see
     * interpolate_from_discontinuous()). The redistanced level set is the solution of one linear
     * system, the L2-projection of a signed distance $d$ onto the continuous space of the cut
     * cells with an interface penalty,
     *
     * $(\phi, v) + \gamma \sum_K h_K \sum_{q \in Q_K} w_q \phi(x_q) v(x_q) = (d, v)$,
     *
     * with the points $Q_K$ of @p surface_quadrature_function (usable interface points) or, in
     * cells without points, the Gauss points of the zero level set $\tilde\Gamma_h$ of
     * $\tilde\phi_h$. The penalty term determines the position of the interface, the L2 term
     * makes the level set a signed distance around it. Both terms scale with $h^{dim}$, i.e.,
     * $\gamma$ is dimensionless.
     *
     * - Signed distance (resolved cells): at the Gauss-Lobatto points ($p+2$ per direction,
     *   including the vertices), $d(x) = \mathrm{sign}(\tilde\phi_h(x)) \min_{K'}
     *   \mathrm{dist}(x, \tilde\Gamma_h \cap K')$, where the closest point on the zero level set
     *   of the polynomial of a cut cell $K'$ within two layers of vertex neighbors is computed by
     *   Newton's method (NarrowBand::internal::search_closest_point()). The distance only uses
     *   the position of $\tilde\Gamma_h$, i.e., it does not depend on $|\nabla\tilde\phi_h|$.
     * - Unresolved cells (if @p interface_points is given): the subcell distance to the points at
     *   the iterated Gauss quadrature
     *   (NarrowBandInterfacePoints::for_each_unresolved_cell());
     *   the penalty term only acts at the usable points of these cells.
     * - Sign check: at the Gauss-Lobatto points ($p+3$ per direction) with $|\tilde\phi_h| >
     *   c h$ (c = @p sign_margin), the redistanced level set must have the sign of
     *   $\tilde\phi_h$.
     * - Blending: the nodes of a violating cell are blended,
     *   $\phi_i = \tilde\phi_i + \theta_i (\phi_i - \tilde\phi_i)$, with
     *   $\theta_i \in \{1, 1/2, 1/4, 1/8, 1/16, 0\}$ decreased by one level in each round, until
     *   no cell violates the check (for $\theta = 0$, the cell has the evaluated level set).
     *
     * There is no iteration, which may fail to converge, and no global fallback: a failure of the
     * sign check only affects the nodes of the cells concerned.
     *
     * @param surface_quadrature_function Points of the penalty term (may be empty).
     * @param interface_points Interface points for the subcell distance (nullptr: none).
     * @param dof_handler_cut DoFHandler of the discontinuous level set.
     * @param level_set_advected_dg Evaluated (discontinuous) level set for the sign check of the
     * subcell distance.
     * @param penalty Dimensionless penalty parameter $\gamma$.
     * @param sign_margin Margin $c$ of the sign check relative to the cell size.
     * @param buffer Distance relative to the cell size, within which the cells around unresolved
     * points are treated as unresolved cells.
     * @param n_subdivisions Subdivisions of the iterated quadrature of the subcell distance.
     */
    GeometricStatistics
    redistance_geometric(const SurfaceQuadratureFunction              &surface_quadrature_function,
                         const NarrowBandInterfacePoints<dim, number> *interface_points,
                         const dealii::DoFHandler<dim>                &dof_handler_cut,
                         const VectorType                             &level_set_advected_dg,
                         const double                                  penalty,
                         const double                                  sign_margin,
                         const double                                  buffer,
                         const unsigned int                            n_subdivisions);

    /**
     * @brief Closed-interface correction of the continuous level set (see the class
     * description): on the faces between the cut cells and the cells, which are not cut, the level
     * set takes the sign of the neighbor cell.
     *
     * @param cell_signs Signs (+1, -1, or 0 if unknown) of the cells, which are not cut, indexed
     * by the active cell index (locally owned and ghost cells).
     * @param offset Minimum magnitude $\epsilon$ of the nodal values on these faces relative to
     * the cell size.
     */
    CorrectionStatistics
    close_interface(const std::vector<int> &cell_signs, const double offset);

    /**
     * @brief Cells, which are not cut, behind the faces between the locally owned cut cells and
     * the cells, which are not cut, on which the continuous level set does not have the sign of
     * the neighbor cell (the interface leaves the cut cells there, see close_interface()).
     *
     * @return Ids of these cells (of the locally owned cut cells of this process; the cells may
     * be ghost cells).
     */
    std::vector<dealii::CellId>
    find_cells_behind_open_faces(const std::vector<int> &cell_signs) const;

    /**
     * @brief Continuous level set (with ghost values).
     */
    const VectorType &
    get_level_set() const;

  private:
    /**
     * @brief Solve the linear system with the matrix system_matrix: direct solver on one
     * process, conjugate gradient method with an algebraic multigrid preconditioner otherwise.
     */
    void
    solve_linear_system(VectorType &solution, const VectorType &rhs) const;

    const dealii::Mapping<dim>      &mapping;
    const unsigned int               fe_degree;
    const dealii::ConditionalOStream pcout;

    /// FE_Q element of the cut cells and FE collection (FE_Nothing for the other cells).
    const dealii::FE_Q<dim>             fe;
    const dealii::hp::FECollection<dim> fe_collection;

    /// DoFHandler and constraints (none without hanging nodes) of the continuous level set.
    dealii::DoFHandler<dim>           dof_handler;
    dealii::AffineConstraints<number> hanging_node_constraints;
    dealii::IndexSet                  locally_owned_dofs;
    dealii::IndexSet                  locally_relevant_dofs;

    /// Continuous level set (with ghost values).
    VectorType level_set;

    /// Constraints and matrix of the geometric redistancing.
    dealii::AffineConstraints<number>      constraints;
    dealii::TrilinosWrappers::SparseMatrix system_matrix;
  };
} // namespace MeltPoolDG::LevelSet

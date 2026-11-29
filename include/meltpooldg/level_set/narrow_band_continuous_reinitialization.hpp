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

#include <meltpooldg/level_set/narrow_band_data.hpp>
#include <meltpooldg/level_set/narrow_band_interface_points.hpp>
#include <meltpooldg/level_set/reinitialization_data.hpp>

#include <functional>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Continuous (CG) variant of the reinitialization of the semi-Lagrangian narrow band.
   *
   * The level set on the cut cells is represented by an FE_Q element of degree $p$ (continuous
   * across the faces between cut cells, unconstrained at the faces to all other cells). The
   * discontinuous storage of the narrow band (cut DoFHandler with FE_DGQ) is kept: the
   * semi-Lagrangian step evaluates a single-valued function at the nodes, i.e., it maps a
   * continuous level set to a continuous level set, and the reinitialization and the subcell
   * distance are computed in the FE_Q space and interpolated back into the FE_DGQ space (exact,
   * since the polynomial spaces of the cells coincide).
   *
   * Reinitialization: fixed-point iteration of Basting & Kuzmin (2013) as in the DG
   * reinitialization on the cut cells, without face terms,
   *
   * $(\nabla \phi^{k+1}, \nabla v) + \gamma (\phi^{k+1}, v)_\Gamma = (g(|\nabla \phi^k|) \nabla
   * \phi^k, \nabla v)$, $g(s) = 1/s$ for $s > 1$, $g(s) = 2 - s$ otherwise,
   *
   * where $\Gamma$ is given by the surface quadrature function (advected points) or, in cells
   * without points, by the zero level set of the level set before the reinitialization. The
   * matrix is assembled once per reinitialization and factorized by a direct solver (on several
   * processes: conjugate gradient method with an algebraic multigrid preconditioner, which is set
   * up once per reinitialization, and a warm start from the current iterate). If the fixed-point
   * iteration does not converge within the maximum number of iterations, the level set before
   * the reinitialization is kept (e.g., in rare cases at the tip of a thin filament, where the
   * distance has no representation in the polynomials of a cell).
   *
   * Subcell distance: L2-projection of the signed distance to the points (evaluated at the subcell
   * quadrature points, see NarrowBandInterfacePoints::for_each_unresolved_cell()) onto the FE_Q
   * space on the union of the unresolved cells, with natural boundary conditions at the boundary
   * of this region. Since the projected cells share their boundary nodes with the adjacent cut
   * cells, the projection is a coupled problem on the region (instead of the cell-wise projection
   * of the DG level set).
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
     * @brief Correction of a point of the penalty term on the zero level set of the evaluated
     * level set (exact pinning, see redistance_geometric()): arguments are the cut cell, the
     * point in real coordinates (input and output) and the unit normal vector of the zero level
     * set at the point. Returns false, if the point could not be corrected (it keeps its
     * position).
     */
    using PenaltyPointCorrection =
      std::function<bool(const typename dealii::Triangulation<dim>::cell_iterator &,
                         dealii::Point<dim> &,
                         const dealii::Tensor<1, dim> &)>;

    /**
     * @brief Statistics of the last reinitialization.
     */
    struct Statistics
    {
      /// Number of DoFs of the continuous level set.
      dealii::types::global_dof_index n_dofs = 0;

      /// Number of fixed-point iterations.
      unsigned int n_iterations = 0;

      /// Whether the fixed-point iteration converged (otherwise, the level set before the
      /// reinitialization is kept).
      bool converged = true;

      /// Maximum change of the nodal values in the last iteration relative to the minimum cell
      /// size of the cut cells.
      double max_update = 0.;

      /// Number of prescribed (projected) DoFs.
      dealii::types::global_dof_index n_prescribed_dofs = 0;
    };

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
     * @param reinit_data Parameters of the reinitialization (interface penalty parameter and
     * fixed-point solver).
     * @param fe_degree Polynomial degree.
     * @param fe_collection_cut FE collection of the cut DoFHandler (FE_DGQ for the cut cells,
     * FE_Nothing otherwise).
     * @param pcout Output stream.
     */
    NarrowBandContinuousReinitialization(const dealii::Mapping<dim>          &mapping,
                                         const dealii::Triangulation<dim>    &triangulation,
                                         const ReinitializationData<number>  &reinit_data,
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
     * @brief Subcell distance: L2-projection of the signed distance to @p interface_points onto
     * the continuous level set on the union of the unresolved cells (natural boundary conditions
     * at the boundary of the region; all other DoFs keep their values). The DoFs of the projected
     * cells are marked as prescribed for reinitialize().
     *
     * @param level_set_advected_dg Advected (discontinuous) level set for the sign check.
     * @param buffer Distance relative to the cell size, within which the cells around unresolved
     * points are projected.
     * @param n_subdivisions Number of subdivisions per direction of the iterated Gauss quadrature
     * of the projection and of the sign check.
     */
    typename NarrowBandInterfacePoints<dim, number>::ProjectionStatistics
    project_subcell_distance(const NarrowBandInterfacePoints<dim, number> &interface_points,
                             const dealii::DoFHandler<dim>                &dof_handler_cut,
                             const VectorType                             &level_set_advected_dg,
                             const double                                  buffer,
                             const unsigned int                            n_subdivisions);

    /**
     * @brief Reinitialization of the continuous level set (fixed-point iteration). If
     * @p keep_prescribed_dofs is true, the DoFs marked by project_subcell_distance() keep their
     * values (Dirichlet values of the other DoFs). If the fixed-point iteration does not converge
     * within the maximum number of nonlinear iterations, the level set before the
     * reinitialization is kept.
     *
     * @return Statistics of the reinitialization.
     */
    Statistics
    reinitialize(const SurfaceQuadratureFunction &surface_quadrature_function,
                 const bool                       keep_prescribed_dofs);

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

      /// Exact pinning: number of corrected points of the penalty term.
      unsigned int n_pinned_points = 0;

      /// Exact pinning: number of points, which could not be corrected.
      unsigned int n_unpinned_points = 0;

      /// Exact pinning: number of cells grazed by the interface (no correction).
      unsigned int n_grazing_cells = 0;

      /// Exact pinning: maximum shift of a corrected point (points of the penalty term and
      /// closest points of the target distance) relative to the cell size.
      double max_pinning_shift = 0.;
    };

    /**
     * @brief Geometric redistancing of the continuous level set (alternative to the elliptic
     * reinitialization reinitialize() with project_subcell_distance()).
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
     * Exact pinning (@p penalty_point_correction given): the Gauss points of $\tilde\Gamma_h$,
     * which are used as points of the penalty term, are corrected by the given function (e.g.,
     * moved onto the zero level set of the exact composition of the reference level set and the
     * characteristic map). The weights and the normal vectors of the points are kept. The target
     * distance is made consistent with the corrected interface: at each point x, $d(x) - s(y)$,
     * where $s(y)$ is the shift of the closest point $y$ on $\tilde\Gamma_h$ along the normal
     * vector (otherwise, the conflict between the penalty term and the L2 term produces a kink of
     * the size of the shift in the redistanced level set, whose interpolation error in the next
     * update is of the same size, and the deviation grows from update to update).
     *
     * @param surface_quadrature_function Points of the penalty term (may be empty).
     * @param interface_points Interface points for the subcell distance (nullptr: none).
     * @param dof_handler_cut DoFHandler of the discontinuous level set.
     * @param level_set_advected_dg Evaluated (discontinuous) level set for the sign check of the
     * subcell distance.
     * @param penalty Dimensionless penalty parameter $\gamma$.
     * @param sign_margin Margin $c$ of the sign check relative to the cell size.
     * @param buffer Buffer of the unresolved cells (see project_subcell_distance()).
     * @param n_subdivisions Subdivisions of the iterated quadrature of the subcell distance.
     * @param penalty_point_correction Exact pinning of the Gauss points of $\tilde\Gamma_h$
     * (empty: none).
     * @param correct_target Exact pinning: shift the target distance consistently.
     * @param pinning_cell_average Exact pinning: apply only the mean shift of the points of each
     * cell (along the normal vector of each point).
     * @param pinning_min_measure Exact pinning: no correction in cells, in which the measure of
     * $\tilde\Gamma_h$ in the unit cell is smaller (cells grazed by the interface).
     */
    GeometricStatistics
    redistance_geometric(const SurfaceQuadratureFunction              &surface_quadrature_function,
                         const NarrowBandInterfacePoints<dim, number> *interface_points,
                         const dealii::DoFHandler<dim>                &dof_handler_cut,
                         const VectorType                             &level_set_advected_dg,
                         const double                                  penalty,
                         const double                                  sign_margin,
                         const double                                  buffer,
                         const unsigned int                            n_subdivisions,
                         const PenaltyPointCorrection &penalty_point_correction = {},
                         const bool                    correct_target           = false,
                         const bool                    pinning_cell_average     = false,
                         const double                  pinning_min_measure      = 0.);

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

    /**
     * @brief Flags of the locally owned cells blended by the last call of redistance_geometric()
     * (indexed by the active cell index; empty before the first call).
     */
    const std::vector<bool> &
    get_blended_cells() const;

  private:
    /**
     * @brief Right-hand side $(g(|\nabla \phi|) \nabla \phi, \nabla v)$ of the fixed-point
     * iteration for the level set @p phi (with ghost values), with the inhomogeneities of the
     * constraints.
     */
    void
    assemble_rhs(const VectorType &phi, VectorType &rhs) const;

    /**
     * @brief Solve the linear system with the matrix system_matrix: direct solver on one
     * process, conjugate gradient method with an algebraic multigrid preconditioner otherwise.
     */
    void
    solve_linear_system(VectorType &solution, const VectorType &rhs) const;

    /**
     * @brief Mark the DoFs of the given locally owned cells in @p mask (with ghost values).
     */
    void
    mark_dofs(const std::vector<bool> &cells, VectorType &mask) const;

    const dealii::Mapping<dim>         &mapping;
    const ReinitializationData<number> &reinit_data;
    const unsigned int                  fe_degree;
    const dealii::ConditionalOStream    pcout;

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

    /// Cells blended by the last geometric redistancing.
    std::vector<bool> blended_cells;

    /// DoFs with prescribed values (1) from the subcell distance (with ghost values).
    VectorType prescribed_dofs;

    /// Constraints, matrix and cell matrices of the current fixed-point iteration.
    dealii::AffineConstraints<number>       constraints;
    dealii::TrilinosWrappers::SparseMatrix  system_matrix;
    std::vector<dealii::FullMatrix<double>> cell_matrices;
  };
} // namespace MeltPoolDG::LevelSet

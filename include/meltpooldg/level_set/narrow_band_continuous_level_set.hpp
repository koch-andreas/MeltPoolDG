#pragma once

#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/vectorization.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/hp/fe_collection.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>

#include <meltpooldg/core/operator_base.hpp>
#include <meltpooldg/core/scratch_data.hpp>
#include <meltpooldg/cut/util.hpp>
#include <meltpooldg/level_set/curvature_data.hpp>
#include <meltpooldg/level_set/normal_vector_data.hpp>
#include <meltpooldg/linear_algebra/preconditioner.hpp>
#include <meltpooldg/post_processing/generic_data_out.hpp>
#include <meltpooldg/utilities/fe_integrator.hpp>

#include <memory>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Matrix-free operator of a weighted mass matrix for a continuous scalar field $u$ on the
   * cut cells of the narrow band,
   *
   * $a(u, w) = (u, w)_{\Omega_\Gamma} + \sum_{K \in \mathcal{T}^\Gamma} \eta_K (\nabla u, \nabla
   * w)_K$,
   *
   * with the damping $\eta_K = c_\eta h_K^2$ (Helmholtz filter as in NormalVectorOperation and
   * CurvatureOperation), where $h_K$ is the cell size. Here, $\Omega_\Gamma$ denotes the union of
   * the cut cells $\mathcal{T}^\Gamma$. The boundary of $\Omega_\Gamma$ is a natural boundary.
   *
   * The field lives on an hp-DoFHandler with FE_Q elements on the cut cells (active FE index
   * NarrowBand::ActiveFEIndex::cut) and FE_Nothing elements (non-dominating) on all other cells,
   * i.e., the field is continuous across the faces between two cut cells. For a block vector, the
   * operator is applied to each block, e.g., to the components of a vector field.
   */
  template <int dim, typename number>
  class NarrowBandContinuousMassOperator : public OperatorMatrixFree<dim, number>
  {
    using OperatorMatrixFree<dim, number>::vmult;
    using OperatorMatrixFree<dim, number>::compute_inverse_diagonal_from_matrixfree;

  public:
    using VectorType          = dealii::LinearAlgebra::distributed::Vector<number>;
    using BlockVectorType     = dealii::LinearAlgebra::distributed::BlockVector<number>;
    using VectorizedArrayType = dealii::VectorizedArray<number>;

    /**
     * @brief Constructor.
     *
     * @param scratch_data Scratch data.
     * @param dof_idx Index of the hp-DoFHandler of the continuous field in @p scratch_data.
     * @param quad_idx Index of the quadrature rule in @p scratch_data.
     * @param damping_factor Factor $c_\eta$ of the damping $\eta_K = c_\eta h_K^2$.
     */
    NarrowBandContinuousMassOperator(const ScratchData<dim, dim, number> &scratch_data,
                                     const unsigned int                   dof_idx,
                                     const unsigned int                   quad_idx,
                                     const number                         damping_factor);

    /**
     * @brief Update the internal data structures after the DoFs have been distributed and the
     * matrix-free data structures have been rebuilt.
     */
    void
    reinit() final;

    /**
     * @brief Apply the operator.
     */
    void
    vmult(VectorType &dst, const VectorType &src) const final;

    /**
     * @brief Apply the operator to each block.
     */
    void
    vmult(BlockVectorType &dst, const BlockVectorType &src) const final;

    /**
     * @brief Compute the sparse matrix of the operator (for matrix-based preconditioners).
     */
    void
    compute_system_matrix_from_matrixfree(
      dealii::TrilinosWrappers::SparseMatrix &system_matrix) const final;

    /**
     * @brief Compute the inverse diagonal of the operator (Jacobi preconditioner).
     */
    void
    compute_inverse_diagonal_from_matrixfree(VectorType &diagonal) const final;

    /**
     * @brief Compute the inverse diagonal of the operator for each block (Jacobi preconditioner).
     */
    void
    compute_inverse_diagonal_from_matrixfree(BlockVectorType &diagonal) const final;

    /**
     * @brief Return true, if the range of cell batches belongs to the cut cells.
     */
    bool
    is_cut_cell_range(const std::pair<unsigned int, unsigned int> &cell_range) const;

    /**
     * @brief Create a cell integrator for the cut cells.
     */
    FECellIntegrator<dim, 1, number>
    create_cell_integrator() const;

  private:
    /**
     * @brief Apply the cell contribution to the DoF values of @p phi (input: source values,
     * output: integrated values).
     */
    void
    cell_operation(FECellIntegrator<dim, 1, number> &phi) const;

    /// Scratch data.
    const ScratchData<dim, dim, number> &scratch_data;

    /// Index of the quadrature rule.
    const unsigned int quad_idx;

    /// Factor of the damping.
    const number damping_factor;

    /// Damping eta_K per cell batch.
    dealii::AlignedVector<VectorizedArrayType> damping;
  };

  /**
   * @brief Continuous level-set field, normal vector and curvature on the cut cells of the narrow
   * band.
   *
   * The level set $\phi_h$ of the semi-Lagrangian narrow band is continuous across the faces
   * between the stored cells, but it is stored in a discontinuous space (FE_DGQ). This class
   * interpolates it into the continuous space $V_h = \{ v \in C^0(\Omega_\Gamma) : v|_K \in
   * Q_p(K), K \in \mathcal{T}^\Gamma \}$ on the union $\Omega_\Gamma$ of the stored cells,
   * $\psi_h = \phi_h$ (exact, no linear system).
   *
   * From $\psi_h$, the normal vector and the curvature are computed in $V_h$ with the Helmholtz
   * filters of NormalVectorOperation and CurvatureOperation (damping $\eta_K = c h_K^2$ with the
   * filter parameters of NormalVectorData and CurvatureData):
   *
   * - normal vector: $(\boldsymbol{n}_h, \boldsymbol{w})_{\Omega_\Gamma} + \sum_K \eta^n_K
   *   (\nabla \boldsymbol{n}_h, \nabla \boldsymbol{w})_K = (\nabla \psi_h,
   *   \boldsymbol{w})_{\Omega_\Gamma}$, followed by the normalization of the nodal values,
   *   i.e., $\boldsymbol{n}_h$ is the interpolant of the unit normal pointing towards increasing
   *   level-set values,
   * - curvature: $(\kappa_h, w)_{\Omega_\Gamma} + \sum_K \eta^\kappa_K (\nabla \kappa_h, \nabla
   *   w)_K = -(\nabla \cdot \boldsymbol{n}_h, w)_{\Omega_\Gamma}$, i.e., $\kappa = -\nabla \cdot
   *   \boldsymbol{n}$ (positive for a circle with positive level-set values inside, as in
   *   MeltPoolDG). Since $\boldsymbol{n}_h$ is continuous, the volume integral is the weak
   *   divergence.
   *
   * The boundary of $\Omega_\Gamma$ (faces to cells, which are not cut) is a natural boundary in
   * both problems. The curvature statistics (mean, minimum and maximum) at the quadrature
   * points of the zero level set of $\psi_h$ are reported (verbosity level 1).
   *
   * The continuous fields live on an hp-DoFHandler with the same active FE indices as the cut
   * DoFHandler of the narrow band (FE_Q on the cut cells, non-dominating FE_Nothing otherwise),
   * which is attached to the scratch data of the narrow band. The normal vector is stored as a
   * block vector with one block per component.
   *
   * Of NormalVectorData and CurvatureData, only the filter parameters, the linear solvers, the
   * verbosity levels and CurvatureData::enable are used.
   *
   * @note The cut cells form a band of one to two cells, whose boundary consists of cell faces
   * (staircase) with a natural boundary condition. The damping $\eta_K = c h_K^2$ acts across the
   * whole band: e.g., the natural boundary condition of the normal vector suppresses its variation
   * along the interface within a layer of the width of the band. Thus, the damping biases the
   * normal vector and the curvature independently of $h$ (circle, $p = 2$: about 13 % for the
   * curvature with $c = 0.5$ for the normal vector, about 1 % with $c = 0.5$ for the curvature
   * only). Without damping (filter parameters zero, the default of the mp-narrow-band
   * application), the curvature on the interface converges with the order $p - 1$.
   */
  template <int dim, typename number>
  class NarrowBandContinuousLevelSet
  {
  public:
    using VectorType      = dealii::LinearAlgebra::distributed::Vector<number>;
    using BlockVectorType = dealii::LinearAlgebra::distributed::BlockVector<number>;

    /**
     * @brief Diagnostics of the last call of compute() (reduced over all processes).
     */
    struct Statistics
    {
      /// Measure of the zero level set of the continuous level set.
      number interface_measure = 0.;

      /// Mean, minimum and maximum of the curvature at the quadrature points of the zero level
      /// set of the continuous level set.
      number mean_curvature = 0.;
      number min_curvature  = 0.;
      number max_curvature  = 0.;

      /// Number of iterations of the linear solvers.
      unsigned int n_iterations_normal    = 0;
      unsigned int n_iterations_curvature = 0;
    };

    /**
     * @brief Constructor. Attaches the hp-DoFHandler of the continuous fields to @p scratch_data.
     *
     * @param scratch_data Scratch data of the narrow band.
     * @param normal_vector_data Parameters of the normal vector.
     * @param curvature_data Parameters of the curvature.
     * @param fe_collection_cut FE collection of the cut DoFHandler of the narrow band.
     * @param fe_degree Polynomial degree of the level-set field.
     * @param cut_dof_idx Index of the cut DoFHandler in @p scratch_data.
     * @param quad_idx Index of the quadrature rule in @p scratch_data.
     */
    NarrowBandContinuousLevelSet(ScratchData<dim, dim, number>       &scratch_data,
                                 const NormalVectorData<number>      &normal_vector_data,
                                 const CurvatureData<number>         &curvature_data,
                                 const dealii::hp::FECollection<dim> &fe_collection_cut,
                                 const unsigned int                   fe_degree,
                                 const unsigned int                   cut_dof_idx,
                                 const unsigned int                   quad_idx);

    /**
     * @brief Distribute the DoFs of the continuous fields with the active FE indices of the cut
     * DoFHandler. Has to be called after the DoFs of the cut DoFHandler have been distributed and
     * before the scratch data is rebuilt.
     */
    void
    distribute_dofs(const dealii::DoFHandler<dim> &dof_handler_cut);

    /**
     * @brief Reinitialize the vectors, operators and preconditioners after the scratch data has
     * been rebuilt.
     */
    void
    reinit();

    /**
     * @brief Compute the continuous level set (interpolation), the normal vector and the
     * curvature from the level-set field on the cut DoFHandler, which is continuous across the
     * faces between the stored cells.
     */
    void
    compute(const VectorType &level_set_dg);

    /**
     * @brief Continuous level-set field.
     */
    const VectorType &
    get_level_set() const;

    /**
     * @brief Unit normal vector (one block per component).
     */
    const BlockVectorType &
    get_normal_vector() const;

    /**
     * @brief Curvature.
     */
    const VectorType &
    get_curvature() const;

    /**
     * @brief hp-DoFHandler of the continuous fields.
     */
    const dealii::DoFHandler<dim> &
    get_dof_handler() const;

    /**
     * @brief Index of the hp-DoFHandler of the continuous fields in the scratch data.
     */
    unsigned int
    get_dof_index() const;

    /**
     * @brief Diagnostics of the last call of compute().
     */
    const Statistics &
    get_statistics() const;

    /**
     * @brief Attach the continuous level set ("level_set_cg"), the normal vector ("normal", vector
     * field) and the curvature ("curvature") to the output.
     *
     * @param prefix Prefix of the names of the output vectors.
     */
    void
    attach_output_vectors(GenericDataOut<dim, number> &data_out,
                          const std::string           &prefix = "") const;

  private:
    /**
     * @brief Nodal interpolation of a DG level set, which is continuous across the faces between
     * the cut cells (average of the values of the adjacent cut cells at shared nodes).
     */
    void
    interpolate(const VectorType &level_set_dg);

    /**
     * @brief Normal vector from the continuous level set.
     */
    void
    compute_normal_vector();

    /**
     * @brief Curvature from the normal vector.
     */
    void
    compute_curvature();

    /**
     * @brief Curvature statistics at the quadrature points of the continuous interface.
     */
    void
    compute_curvature_statistics();

    /**
     * @brief Print the diagnostics.
     */
    void
    print_statistics() const;

    /// Scratch data.
    ScratchData<dim, dim, number> &scratch_data;

    /// Parameters.
    const NormalVectorData<number> normal_vector_data;
    const CurvatureData<number>    curvature_data;

    /// Polynomial degree.
    const unsigned int fe_degree;

    /// Index of the cut DoFHandler (DG level set) and of the quadrature rule.
    const unsigned int cut_dof_idx;
    const unsigned int quad_idx;

    /// FE collection of the continuous fields (FE_Q on the cut cells).
    const dealii::hp::FECollection<dim> fe_collection;

    /// FE collection of the vector-valued output of the normal vector.
    const dealii::hp::FECollection<dim> fe_collection_vector;

    /// hp-DoFHandler and (hanging-node) constraints of the continuous fields.
    dealii::DoFHandler<dim>           dof_handler;
    dealii::AffineConstraints<number> constraints;

    /// Index of the hp-DoFHandler in the scratch data.
    const unsigned int dof_idx;

    /// Element of the cut cells.
    const dealii::FE_Q<dim> fe_point;

    /// Operators of the normal vector and the curvature.
    NarrowBandContinuousMassOperator<dim, number> normal_operator;
    NarrowBandContinuousMassOperator<dim, number> curvature_operator;

    /// Preconditioners.
    Preconditioner<dim, BlockVectorType, number> normal_preconditioner;
    Preconditioner<dim, VectorType, number>      curvature_preconditioner;

    /// Continuous fields and right-hand sides.
    VectorType      level_set;
    VectorType      rhs;
    BlockVectorType normal_vector;
    BlockVectorType rhs_normal;
    VectorType      curvature;

    /// Diagnostics.
    Statistics statistics;

    /// DoFHandler and vector of the vector-valued output of the normal vector.
    mutable dealii::DoFHandler<dim> dof_handler_vector;
    mutable VectorType              normal_vector_output;
  };
} // namespace MeltPoolDG::LevelSet

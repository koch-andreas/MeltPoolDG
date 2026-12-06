#pragma once

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>

#include <deal.II/hp/fe_collection.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <meltpooldg/core/scratch_data.hpp>
#include <meltpooldg/level_set/curvature_data.hpp>
#include <meltpooldg/level_set/narrow_band_advection_DG_operator.hpp>
#include <meltpooldg/level_set/narrow_band_bound_preserving_limiter.hpp>
#include <meltpooldg/level_set/narrow_band_characteristic_map.hpp>
#include <meltpooldg/level_set/narrow_band_closest_point_extension.hpp>
#include <meltpooldg/level_set/narrow_band_continuous_level_set.hpp>
#include <meltpooldg/level_set/narrow_band_continuous_reinitialization.hpp>
#include <meltpooldg/level_set/narrow_band_data.hpp>
#include <meltpooldg/level_set/narrow_band_geometric_reconstruction.hpp>
#include <meltpooldg/level_set/narrow_band_ghost_penalty_extension.hpp>
#include <meltpooldg/level_set/narrow_band_interface_points.hpp>
#include <meltpooldg/level_set/narrow_band_semi_lagrangian_advection.hpp>
#include <meltpooldg/level_set/normal_vector_data.hpp>
#include <meltpooldg/level_set/reinitialization_data.hpp>
#include <meltpooldg/level_set/reinitialization_elliptic_operation.hpp>
#include <meltpooldg/post_processing/generic_data_out.hpp>
#include <meltpooldg/time_integration/solution_history.hpp>
#include <meltpooldg/time_integration/time_integrator_base.hpp>

#include <boost/serialization/vector.hpp>

#include <functional>
#include <limits>
#include <memory>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Narrow-band DG level-set method, where the level-set field is primarily defined on the
   * cells intersected by the interface (cut cells) and advected on the narrow band of the cut
   * cells and their face neighbors.
   *
   * The level-set field lives on two hp-DoFHandlers (see NarrowBand::ActiveFEIndex): the cut
   * DoFHandler (FE_DGQ on the cut cells $\mathcal{T}^\Gamma$) and the band DoFHandler (FE_DGQ on
   * the narrow band $\mathcal{T}^B = \mathcal{T}^\Gamma \cup \mathcal{T}^N$, where
   * $\mathcal{T}^N$ are the face neighbors of the cut cells). Both DoFHandlers are rebuilt
   * whenever the cut cells change. One time step $t^n \to t^{n+1}$ consists of
   *
   * 1. S4: the advection of the extended level-set field on the band
   *    $\mathcal{T}^{B,n}$ with an explicit upwind DG scheme (see
   *    NarrowBandAdvectionDGOperator),
   * 2. S1: the determination of the new cut cells $\mathcal{T}^{\Gamma,n+1} \subset
   *    \mathcal{T}^{B,n}$ and of the new band; the DoF values of the new cut cells are transferred
   *    cell-wise (the DoFHandlers and the matrix-free data structures are only rebuilt if the
   *    cut cells have changed). Optionally, only the face neighbors of cut cells with a
   *    sufficient volume fraction of the positive phase are activated (see
   *    NarrowBandData::neighbor_activation_volume_fraction) and/or only the face neighbors, into
   *    which the velocity points from the cut cells (see NarrowBandData::neighbor_activation; the
   *    DoFHandlers are then rebuilt in every time step),
   * 3. S5: the elliptic reinitialization on the new cut cells (only SIPG coupling between cut
   *    cells, optionally only across the faces crossed by the interface, see
   *    ReinitializationEllipticOperatorFixedPointIntersectedCells), if the reinitialization
   *    criterion is met,
   * 4. S2: the extension of the level-set field from the new cut cells to the new neighbor cells,
   *    either by the global face-based ghost-penalty extension (see
   *    NarrowBandGhostPenaltyExtension) or by the closest-point extension (see
   *    NarrowBandClosestPointExtension).
   *
   * For the semi-Lagrangian band (NarrowBandType::semi_lagrangian), the level set is only stored
   * on the cut cells. In each time step, it is evaluated on the cut cells and their vertex
   * neighbors (candidate cells) by the semi-Lagrangian advection (see
   * NarrowBandSemiLagrangianAdvection), which replaces steps 1 and 4; the new cut cells are
   * determined from the candidate cells (step 2) and reinitialized (step 3). For the continuous
   * level set space (NarrowBandLevelSetSpace::continuous), the reinitialization is computed in
   * the continuous space (see NarrowBandContinuousReinitialization), and the zero level set is
   * closed after step 3 (NarrowBandData::closed_interface_correction): on the faces between the
   * cut cells and the cells, which are not cut, the level set takes the sign of the neighbor cell.
   *
   * For the advected band (NarrowBandType::advected_layers), the band consists of the cut cells
   * and NarrowBandData::n_layers layers of vertex neighbors, which are advected together with
   * the cut cells (step 4 is omitted). Whenever the cut cells change, the band is rebuilt: the
   * advected level set of the cells of the old band is transferred cell-wise and newly added
   * cells, which belong to the outermost layer if the interface moves less than one cell per time
   * step, are initialized by geometric redistancing (closest point on the discrete interface, see
   * NarrowBandClosestPointExtension::redistance()). Larger displacements are reported by a
   * warning (one layer: the interface reaches the outer boundary of the band, see
   * NarrowBand::count_band_boundary_crossings(); more layers: new cells in the first layer). After
   * the elliptic reinitialization of the cut cells, all cells of the layers are redistanced
   * geometrically.
   *
   * Optionally, an artificial viscosity is added to the advection in the cells flagged by a modal
   * smoothness indicator (see NarrowBandData::ArtificialViscosity and
   * NarrowBandAdvectionDGOperator::compute_artificial_viscosity()).
   *
   * Optionally (NarrowBandData::ThinFeatureRemoval), thin features of the advected level set,
   * which cannot be resolved by the cells (e.g., the tip of a stretched filament), are removed
   * before the new cut cells are determined (see NarrowBand::remove_thin_features()).
   *
   * For the advected band with the redistancing NarrowBandRedistancing::signed_distance, the
   * signs of the cells, which are not cut, are tracked (cell_signs), and the geometric
   * redistancing of the layers sets the signed distance with the tracked sign of each cell, i.e.,
   * it never creates an interface.
   *
   * Optionally, the advection is limited after each stage of the SSP Runge-Kutta scheme by a
   * bound-preserving limiter (local maximum principle or sign preservation, see
   * NarrowBandBoundPreservingLimiter).
   *
   * Optionally (NarrowBandData::ContinuousLevelSet), a continuous level-set field is computed on
   * the cut cells at the end of each time step and after setting the initial condition by the
   * constrained L2-projection of the DG level set (S6), and the normal vector and the curvature
   * are computed from it (S7, see NarrowBandContinuousLevelSet). The continuous level set does
   * not feed back into the DG level set.
   *
   * The velocity extension (S3) is not part of this class. The advection velocity is prescribed
   * by a function.
   *
   * The DoFHandlers are attached to the given ScratchData object, which is rebuilt whenever the
   * cut cells change. All DoFHandlers (band, cut and, optionally, the continuous fields) share the
   * same active FE indices, as required by MatrixFree for several hp-DoFHandlers.
   *
   * @note Only triangulations without hanging nodes and without periodic boundaries are
   * supported. The time step size has to satisfy the CFL condition such that the interface does
   * not leave the band within one time step.
   */
  template <int dim, typename number>
  class NarrowBandLevelSetOperation
  {
  public:
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    /**
     * Level-set function evaluated at a point of a given cell.
     */
    using CellwiseFunction =
      std::function<number(const dealii::CellAccessor<dim, dim> &, const dealii::Point<dim> &)>;

    /**
     * Function for the output of the intermediate states of the advection of a time step from
     * $t^n$ to $t^{n+1} = t^n + \Delta t$ (see set_stage_output_function()). Arguments: stage
     * $s$, time $t^n$, time-step size $\Delta t$, level-set field on the cut cells (cut
     * DoFHandler) and level-set field on the band (band DoFHandler). The ghost values of both
     * vectors are updated.
     */
    using StageOutputFunction = std::function<
      void(const unsigned int, const number, const number, const VectorType &, const VectorType &)>;

    /**
     * @brief Constructor.
     *
     * @param scratch_data Scratch data, to which the DoFHandlers and the quadrature rule are
     * attached. It is rebuilt whenever the narrow band changes. No other hp-DoFHandler may be
     * attached (except the DoFHandler of the continuous level set, which is attached by this
     * class), since MatrixFree requires the same active FE indices for all hp-DoFHandlers.
     * @param triangulation Triangulation.
     * @param narrow_band_data Parameters of the narrow-band method.
     * @param reinit_data Parameters of the elliptic reinitialization on the cut cells.
     * @param fe_degree Polynomial degree of the level-set field.
     * @param velocity_function Advection velocity.
     * @param normal_vector_data Parameters of the normal vector of the continuous level set
     * (NarrowBandData::ContinuousLevelSet). If nullptr, the default parameters without damping
     * (filter parameter zero) are used.
     * @param curvature_data Parameters of the curvature of the continuous level set. If nullptr,
     * the default parameters without damping (filter parameter zero) are used.
     */
    NarrowBandLevelSetOperation(ScratchData<dim, dim, number>                &scratch_data,
                                const dealii::Triangulation<dim>             &triangulation,
                                const NarrowBandData<number>                 &narrow_band_data,
                                const ReinitializationData<number>           &reinit_data,
                                const unsigned int                            fe_degree,
                                const std::shared_ptr<dealii::Function<dim>> &velocity_function,
                                const NormalVectorData<number> *normal_vector_data = nullptr,
                                const CurvatureData<number>    *curvature_data     = nullptr);

    /**
     * @brief Set the initial condition.
     *
     * The candidates of the cut cells are determined from the analytical function with
     * dealii::NonMatching::MeshClassifier. The function is interpolated onto the band of these
     * candidates, and the cut cells are determined from the interpolated field. Finally, the
     * level-set field is interpolated onto the cut cells, optionally reinitialized and extended to
     * the neighbor cells.
     *
     * @param level_set_function Initial level-set function.
     * @param do_reinitialize Reinitialize the initial level-set field on the cut cells.
     * @param cellwise_level_set_function Optional level-set function, which is evaluated with the
     * cell and is interpolated onto the cut cells instead of @p level_set_function (the cut cells
     * and the signs of the other cells are still determined from @p level_set_function). It allows
     * for an initial level set that jumps across the faces between the cut cells, e.g., the signed
     * distance function of the interface branch of each cut cell.
     */
    void
    set_initial_condition(const dealii::Function<dim> &level_set_function,
                          const bool                   do_reinitialize             = false,
                          const CellwiseFunction      &cellwise_level_set_function = {});

    /**
     * @brief Advance the level-set field by one time step.
     *
     * @param time Time at the beginning of the time step.
     * @param time_step Time step size.
     * @param time_step_number Number of the time step (starting at one), used for the
     * frequency-based reinitialization.
     */
    void
    advance_time_step(const number       time,
                      const number       time_step,
                      const unsigned int time_step_number);

    /**
     * @brief Set a function, which is called during advance_time_step() with the intermediate
     * states of the advection (e.g., for the output for debugging; an empty function disables the
     * calls):
     * - stage $s = 0$: the level set at the beginning of the time step, i.e., the band after the
     *   extension (NarrowBandType::extension) or the redistancing of the layers of the previous
     *   time step (for the first time step: the initial extended band), which is the initial value
     *   of the advection,
     * - stages $s = 1, \dots, S$: the level set on the band after each stage of the explicit
     *   Runge-Kutta scheme (after the bound-preserving limiter, if enabled), i.e., the vector
     *   passed to the stage post-processing of the time integrator (for the SSP Runge-Kutta
     *   schemes: the stage solutions $\phi^{(s)}$ with $\phi^{(S)} = \phi^{n+1}$). The level set of
     *   the cut cells is the restriction of the stage to the cut cells at the beginning of the
     *   time step. For NarrowBandType::semi_lagrangian, stage 1 is the semi-Lagrangian advection.
     *
     * The last stage is the advected level set before the update of the band, the
     * reinitialization and the extension (S1, S5, S2).
     */
    void
    set_stage_output_function(const StageOutputFunction &function);

    /**
     * @brief Level-set field on the cut cells (cut DoFHandler).
     */
    const VectorType &
    get_level_set() const;

    /**
     * @brief Extended level-set field on the narrow band (band DoFHandler).
     */
    const VectorType &
    get_level_set_band() const;

    /**
     * @brief Cut DoFHandler.
     */
    const dealii::DoFHandler<dim> &
    get_dof_handler_cut() const;

    /**
     * @brief Band DoFHandler.
     */
    const dealii::DoFHandler<dim> &
    get_dof_handler_band() const;

    /**
     * @brief Continuous level set, normal vector and curvature on the cut cells (nullptr, if
     * NarrowBandData::ContinuousLevelSet::enable is false).
     */
    const NarrowBandContinuousLevelSet<dim, number> *
    get_continuous_level_set() const;

    /**
     * @brief Attach the level-set field on the cut cells ("level_set") and the extended level-set
     * field on the band ("level_set_band") to the output. If enabled, the continuous level set
     * ("level_set_cg"), the normal vector ("normal") and the curvature ("curvature") are attached
     * as well.
     */
    void
    attach_output_vectors(GenericDataOut<dim, number> &data_out) const;

    /**
     * @brief Compute the CFL number of the advection on the current band.
     *
     * @param time Time at which the velocity is evaluated.
     * @param time_step Time step size.
     */
    number
    compute_cfl_number(const number time, const number time_step) const;

    /**
     * @brief Restart: attach the cell-wise state of the narrow band to the triangulation, such
     * that it is written by the next call of Triangulation::save(). For each locally owned cell,
     * the cut-cell flag, the flag of the cut cells without activated face neighbors, the active FE
     * index of the band, the signs of the cell (semi-Lagrangian band) and the DoF values of the
     * level set on the cut cells and on the band (all vectors of the solution history) are
     * stored; with sub-cycling, also the cut-cell flag, the sign and the level set of the
     * reference and, with the characteristic map, the displacement since the reference on the
     * candidate cells of the reference. The state, which is the same on all processes (e.g., the
     * advected interface points), is written by serialize().
     */
    void
    prepare_for_serialization();

    /**
     * @brief Restart: restore the state of the narrow band (instead of set_initial_condition())
     * after the triangulation has been loaded by Triangulation::load() from the files written
     * after prepare_for_serialization() and after the state, which is the same on all processes,
     * has been read by serialize(). The DoF system is set up for the restored cut cells and
     * band, the DoF values are set, and the continuous level set (if enabled) is computed. The
     * next time step continues exactly as the time step after the one, in which the state was
     * saved (with the same number of processes).
     */
    void
    deserialize();

    /**
     * @brief Restart: write or read the state of the narrow band, which is the same on all
     * processes (times of the downstream neighbor activation, sub-cycling counters and time of
     * the reference, flags of the cell-wise data and the advected interface points). It is
     * written on one process and read on all processes before deserialize().
     */
    template <class Archive>
    void
    serialize(Archive &ar, const unsigned int /*version*/)
    {
      // parameters, which determine the layout of the cell-wise data
      unsigned int type   = static_cast<unsigned int>(narrow_band_data.type);
      unsigned int degree = fe_degree;
      bool         points = static_cast<bool>(interface_points);
      ar & type;
      ar & degree;
      ar & points;
      AssertThrow(type == static_cast<unsigned int>(narrow_band_data.type) and degree == fe_degree,
                  dealii::ExcMessage("The restart data was written with a different type of the "
                                     "narrow band or a different polynomial degree."));
      AssertThrow(points == static_cast<bool>(interface_points),
                  dealii::ExcMessage(
                    "The restart data was written with a different reinitialization interface "
                    "(advected interface points with and without)."));

      if constexpr (Archive::is_saving::value)
        update_restart_flags();

      ar & neighbor_activation_times;
      ar & time_reference;
      ar & n_steps_since_reference;
      ar & n_reference_updates;
      ar & has_small_cut_cells_on_restart;
      ar & has_cell_signs_on_restart;
      ar & has_reference_on_restart;
      // only stored with the displacement-based reinitialization (restart data written without it
      // remains readable)
      if (narrow_band_data.reinitialization_displacement > 0.)
        ar & displacement_since_reinitialization;
      if (narrow_band_data.geometric_reconstruction.enable and
          narrow_band_data.geometric_reconstruction.displacement > 0.)
        ar & displacement_since_reconstruction;
      if (interface_points)
        ar &*interface_points;
    }

  private:
    /**
     * @brief Distribute the DoFs of the cut and the band DoFHandler for the given cut cells,
     * rebuild the matrix-free data structures and reinitialize all vectors and operators.
     *
     * @param is_cut_cell Flags indexed by the active cell index, which are true for the locally
     * owned cut cells.
     * @param is_small_cut_cell_in Flags indexed by the active cell index, which are true for the
     * locally owned cut cells, whose face neighbors are not activated (see
     * NarrowBand::distribute_dofs()). If empty, all face neighbors of the cut cells are activated.
     *
     * For the downstream neighbor activation (NarrowBandData::neighbor_activation), the face
     * neighbors are only activated across the faces, across which the velocity points into the
     * neighbor at the times neighbor_activation_times.
     */
    void
    setup_dof_system(const std::vector<bool> &is_cut_cell,
                     const std::vector<bool> &is_small_cut_cell_in = {});

    /**
     * @brief Determine the locally owned cut cells, whose volume fraction of the positive phase is
     * below NarrowBandData::neighbor_activation_volume_fraction.
     *
     * @param is_cut_cell Flags of the locally owned cut cells.
     * @param volume_fractions Volume fractions of the positive phase of the locally owned cut
     * cells (see NarrowBand::compute_cut_cells()).
     *
     * @return Flags indexed by the active cell index; empty if all face neighbors of the cut
     * cells are activated.
     */
    std::vector<bool>
    compute_small_cut_cells(const std::vector<bool>   &is_cut_cell,
                            const std::vector<number> &volume_fractions) const;

    /**
     * @brief Elliptic reinitialization of the level-set field on the cut cells (S5): for the
     * semi-Lagrangian band, the continuous reinitialization with the interface points
     * (reinitialize_continuous()), otherwise the DG reinitialization with the interface penalty at
     * the zero level set of the level set before the reinitialization.
     */
    void
    reinitialize();

    /**
     * @brief Reinitialization of the semi-Lagrangian band in the continuous level set space (see
     * NarrowBandContinuousReinitialization): the level set of the cut cells is interpolated into
     * the continuous space; the cut cells around unresolved points receive the L2-projection of
     * the signed distance to the points (subcell distance), and the other cut cells are
     * reinitialized by the elliptic reinitialization with the interface penalty at the usable
     * points (cells without usable points: zero level set), which keeps the subcell distance as
     * prescribed values. The result is interpolated back.
     */
    void
    reinitialize_continuous();

    /**
     * @brief Closed-interface correction of the level set of the cut cells (continuous level set
     * space, see NarrowBandContinuousReinitialization::close_interface()): on the faces between
     * the cut cells and the cells, which are not cut, the level set takes the sign of the neighbor
     * cell (cell_signs). No effect for the discontinuous space or if the correction is disabled.
     * With NarrowBandData::level_set_layers, the minimum of s phi / h on the outer faces of the
     * stored cells is printed (diagnostics); if it is not positive, i.e., the zero level set
     * reaches the outer faces, the correction is applied in this time step also if it is disabled
     * (fallback), so that the phases are watertight by construction.
     */
    void
    close_interface();

    /**
     * @brief Return true for the semi-Lagrangian band with NarrowBandData::level_set_layers > 0.
     */
    bool
    has_level_set_layers() const;

    /**
     * @brief Semi-Lagrangian band with NarrowBandData::level_set_layers: the cells, on which the
     * level set is stored (cut cells and NarrowBandData::level_set_layers layers of vertex
     * neighbors). If @p dof_handler_evaluation is given, the layers are restricted to its cells with
     * DoFs (the cells, on which the level set has been evaluated); a warning is printed for the
     * cells of the layers outside of them. Without layers, @p is_cut_cell is returned. The number
     * of cut cells is stored for the band statistics.
     */
    std::vector<bool>
    compute_stored_cells(const std::vector<bool>       &is_cut_cell,
                         const dealii::DoFHandler<dim> *dof_handler_evaluation);

    /**
     * @brief Copy the level-set field of the cut cells to the band and extend it to the
     * neighbor cells (S2).
     */
    void
    extend();

    /**
     * @brief Return true for the advected band (NarrowBandType::advected_layers).
     */
    bool
    is_advected_band() const;

    /**
     * @brief Semi-Lagrangian band: update the signs of the locally owned candidate cells, which are
     * not cut, from the cell means of the level set on the band, and communicate the signs to the
     * ghost cells. If @p function is given, the signs of all locally owned cells are initialized
     * from its values at the cell centers.
     *
     * @param is_cut_cell Flags of the locally owned cut cells.
     * @param function Level-set function for the initialization (optional).
     */
    void
    update_cell_signs(const std::vector<bool> &is_cut_cell, const dealii::Function<dim> *function);

    /**
     * @brief As above, with the candidate cells of @p dof_handler_band and the level set
     * @p level_set_band on them.
     */
    void
    update_cell_signs(const std::vector<bool>       &is_cut_cell,
                      const dealii::Function<dim>   *function,
                      const dealii::DoFHandler<dim> &dof_handler_band,
                      const VectorType              &level_set_band);

    /**
     * @brief Closed-interface correction with activation (also as the fallback with the level
     * set layers): store the level set of the locally owned candidate cells (cells with DoFs of
     * @p dof_handler_candidates), which are not cut, in candidate_cell_values.
     */
    void
    store_candidate_cell_values(const dealii::DoFHandler<dim> &dof_handler_candidates,
                                const VectorType              &level_set_candidates,
                                const std::vector<bool>       &is_cut_cell);

    /**
     * @brief Return true for the semi-Lagrangian band with sub-cycling of the level-set update
     * (NarrowBandData::level_set_update_cfl > 0).
     */
    bool
    is_subcycling() const;

    /**
     * @brief Sub-cycling: store the current level set of the cut cells, the signs of the cells and
     * the time @p time as the reference, from which the level set of the following time steps
     * is evaluated, and distribute the DoFs of its cut cells and candidate cells.
     */
    void
    set_reference(const number time);

    /**
     * @brief Return true for the semi-Lagrangian band (NarrowBandType::semi_lagrangian).
     */
    bool
    is_semi_lagrangian() const;

    /**
     * @brief Return true for the bands of the cut cells and layers of vertex neighbors (advected
     * band with NarrowBandData::n_layers layers, semi-Lagrangian band with one layer of candidate
     * cells).
     */
    bool
    is_layered_band() const;

    /**
     * @brief Return true, if the signs of the cells, which are not cut, are tracked (cell_signs):
     * semi-Lagrangian band and advected band with the redistancing
     * NarrowBandRedistancing::signed_distance.
     */
    bool
    tracks_cell_signs() const;

    /**
     * @brief Advected band: copy the (reinitialized) level-set field of the cut cells to the band
     * and redistance all cells of the layers geometrically (see
     * NarrowBandClosestPointExtension::redistance()).
     */
    void
    redistance_layers();

    /**
     * @brief Restart: set the flags of the cell-wise data from the current state.
     */
    void
    update_restart_flags();

    /**
     * @brief Communicate the signs of the locally owned cells to the ghost cells (see cell_signs).
     */
    void
    exchange_cell_signs(std::vector<int> &signs) const;

    /**
     * @brief Print the size of the narrow band.
     */
    void
    print_band_statistics() const;

    /**
     * @brief Compute the continuous level set, the normal vector and the curvature from the
     * level-set field on the cut cells (S6, S7), if enabled.
     */
    void
    update_continuous_level_set();

    /**
     * @brief Call the stage output function (if set) with the stage @p stage of the advection
     * from @p time to @p time + @p time_step. The ghost values of @p level_set_band_stage are
     * updated for the call and are restored afterwards.
     */
    void
    output_stage(const unsigned int stage,
                 const number       time,
                 const number       time_step,
                 const VectorType  &level_set_band_stage);

    /// Scratch data.
    ScratchData<dim, dim, number> &scratch_data;

    /// Parameters of the narrow-band method.
    const NarrowBandData<number> &narrow_band_data;

    /// Parameters of the reinitialization.
    const ReinitializationData<number> &reinit_data;

    /// Polynomial degree of the level-set field.
    const unsigned int fe_degree;

    /// FE collections of the band and the cut DoFHandler.
    const dealii::hp::FECollection<dim> fe_collection_band;
    const dealii::hp::FECollection<dim> fe_collection_cut;

    /// DoFHandlers and (empty) constraints of the band and the cut cells.
    dealii::DoFHandler<dim>           dof_handler_band;
    dealii::DoFHandler<dim>           dof_handler_cut;
    dealii::AffineConstraints<number> constraints_band;
    dealii::AffineConstraints<number> constraints_cut;

    /// Indices of the DoFHandlers and the quadrature rule in the scratch data.
    unsigned int band_dof_idx;
    unsigned int cut_dof_idx;
    unsigned int quad_idx;

    /// Level-set field on the cut cells.
    VectorType level_set;

    /// Flags of the locally owned cut cells, whose face neighbors are not activated (indexed by
    /// the active cell index; empty if all face neighbors of the cut cells are activated).
    std::vector<bool> is_small_cut_cell;

    /// Times at which the velocity is evaluated for the downstream neighbor activation (beginning
    /// and end of the next time step).
    std::vector<double> neighbor_activation_times;

    /// Level-set field on the band; the current solution of the solution history.
    TimeIntegration::SolutionHistory<VectorType> solution_history_band;

    /// Elliptic reinitialization on the cut cells.
    std::unique_ptr<ReinitializationEllipticOperation<dim, number>> reinit_operation;

    /// Reinitialization and subcell distance in the continuous level set space (optional, see
    /// NarrowBandData::level_set_space).
    std::unique_ptr<NarrowBandContinuousReinitialization<dim, number>> continuous_reinitialization;

    /// Trusted insertion of the interface points: whether the last reinitialization of the
    /// continuous level set kept the level set before the reinitialization (elliptic, not
    /// converged) and the cells blended by the last geometric reinitialization.
    bool              last_reinitialization_failed = false;
    std::vector<bool> untrusted_cells;

    /// Ghost-penalty extension.
    const NarrowBandGhostPenaltyExtension<dim, number> ghost_penalty_extension;

    /// Closest-point extension.
    const NarrowBandClosestPointExtension<dim, number> closest_point_extension;

    /// Semi-Lagrangian advection (NarrowBandType::semi_lagrangian).
    const NarrowBandSemiLagrangianAdvection<dim, number> semi_lagrangian_advection;

    /// Geometric reconstruction of the advected band (NarrowBandData::GeometricReconstruction).
    const NarrowBandGeometricReconstruction<dim, number> geometric_reconstruction;

    /// Interface points of the semi-Lagrangian band (interface penalty term of the
    /// reinitialization, subcell distance).
    std::unique_ptr<NarrowBandInterfacePoints<dim, number>> interface_points;

    /// Semi-Lagrangian band and advected band with the redistancing
    /// NarrowBandRedistancing::signed_distance (see tracks_cell_signs()): signs (+1, -1) of the
    /// level set on the locally owned and ghost cells, which are not cut, indexed by the active
    /// cell index (0: unknown). The sign of a cell only changes if the interface passes through
    /// it, i.e., the signs are updated on the candidate cells (cells of the band) in each time
    /// step.
    std::vector<int> cell_signs;

    /// Closed-interface correction: level set of the semi-Lagrangian step on the locally owned
    /// candidate cells, which are not cut (indexed by the active cell index; empty vectors for
    /// the other cells), for the cells added to the cut cells behind open faces.
    std::vector<dealii::Vector<number>> candidate_cell_values;

    /// NarrowBandData::level_set_layers: number of cut cells among the stored cells (summed over
    /// all processes; band statistics).
    unsigned int n_cut_cells_of_stored_cells = 0;

    /// Sub-cycling (NarrowBandData::level_set_update_cfl): reference level set on its cut cells,
    /// level set evaluated from it on the candidate cells of the reference, signs of the cells at
    /// the reference time, reference time (NaN until the first time step), number of time steps
    /// since the reference and number of updates of the reference.
    dealii::DoFHandler<dim> dof_handler_cut_reference;
    dealii::DoFHandler<dim> dof_handler_band_reference;
    VectorType              level_set_reference;
    VectorType              level_set_band_reference;
    std::vector<int>        cell_signs_reference;
    number                  time_reference          = std::numeric_limits<number>::quiet_NaN();
    unsigned int            n_steps_since_reference = 0;
    unsigned int            n_reference_updates     = 0;

    /// Advected band with NarrowBandData::Extension::cut_clipped_cells: flags of the locally owned
    /// cells, which have been cleared by the thin feature removal and have not been cut since
    /// (they are not treated as clipped cells).
    std::vector<bool> is_cleared_cell;

    /// Advected band with NarrowBandData::Extension::cut_clipped_cells: flags of the locally owned
    /// clipped cells of the current time step, in which the quadrature generator finds no interface
    /// after the redistancing by the Taylor expansion (excluded from the redistancing of the
    /// layers in this time step).
    std::vector<bool> is_unresolved_clipped_cell;

    /// Displacement-based reinitialization (NarrowBandData::reinitialization_displacement):
    /// estimated displacement of the interface since the last reinitialization (sum of
    /// max |u| dt).
    number displacement_since_reinitialization = 0.;

    /// Geometric reconstruction with NarrowBandData::GeometricReconstruction::displacement:
    /// estimated displacement of the interface since the last reconstruction (sum of max |u| dt).
    number displacement_since_reconstruction = 0.;

    /// Sub-cycling with the characteristic map (NarrowBandData::level_set_update_characteristics):
    /// displacement of the nodes of the candidate cells of the reference since the reference.
    std::unique_ptr<NarrowBandCharacteristicMap<dim, number>> characteristic_map;

    /// Restart: flags of the cell-wise data (see prepare_for_serialization() and serialize()):
    /// the flags of the cut cells without activated face neighbors, the signs of the cells and the
    /// reference of the sub-cycling are stored.
    bool has_small_cut_cells_on_restart = false;
    bool has_cell_signs_on_restart      = false;
    bool has_reference_on_restart       = false;

    /// Advection operator on the band.
    NarrowBandAdvectionDGOperator<dim, number> advection_operator;

    /// Advection velocity.
    std::shared_ptr<dealii::Function<dim>> velocity_function;

    /// Bound-preserving limiter of the advection.
    NarrowBandBoundPreservingLimiter<dim, number> advection_limiter;

    /// Artificial viscosity of the advection (constant per cell, on the band DoFHandler).
    VectorType artificial_viscosity;

    /// Explicit time integrator of the advection.
    std::unique_ptr<TimeIntegration::TimeIntegratorBase<number>> time_integrator;

    /// Continuous level set, normal vector and curvature on the cut cells (optional).
    std::unique_ptr<NarrowBandContinuousLevelSet<dim, number>> continuous_level_set;

    /// Output of the intermediate states of the advection (optional).
    StageOutputFunction stage_output_function;

    /// Level-set field on the cut cells of a stage of the advection (stage output).
    VectorType level_set_stage;
  };
} // namespace MeltPoolDG::LevelSet

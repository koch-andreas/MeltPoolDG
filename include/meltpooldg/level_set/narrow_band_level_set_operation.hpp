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
#include <meltpooldg/level_set/narrow_band_characteristic_map.hpp>
#include <meltpooldg/level_set/narrow_band_continuous_level_set.hpp>
#include <meltpooldg/level_set/narrow_band_continuous_reinitialization.hpp>
#include <meltpooldg/level_set/narrow_band_data.hpp>
#include <meltpooldg/level_set/narrow_band_interface_points.hpp>
#include <meltpooldg/level_set/narrow_band_semi_lagrangian_advection.hpp>
#include <meltpooldg/level_set/normal_vector_data.hpp>
#include <meltpooldg/post_processing/generic_data_out.hpp>

#include <boost/serialization/vector.hpp>

#include <functional>
#include <limits>
#include <memory>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Semi-Lagrangian narrow-band level-set method with advected interface points.
   *
   * The level set is stored on the cells intersected by the interface (cut cells) and one layer
   * of their vertex neighbors (stored cells). Two hp-DoFHandlers are used (see
   * NarrowBand::ActiveFEIndex): the cut DoFHandler (FE_DGQ on the stored cells; the level set is
   * continuous across the faces between them) and the band DoFHandler (FE_DGQ on the stored
   * cells and their vertex neighbors, the candidate cells). Both DoFHandlers are rebuilt whenever
   * the stored cells change. One time step $t^n \to t^{n+1}$ consists of
   *
   * 1. the semi-Lagrangian advection: the level set is evaluated at the foot points of the nodes
   *    of the stored and the candidate cells (see NarrowBandSemiLagrangianAdvection); with
   *    sub-cycling (NarrowBandData::level_set_update_cfl > 0), the level set of the last reference
   *    is evaluated at the foot points of the nodes at the time of the reference, which are given
   *    by the characteristic map (see NarrowBandCharacteristicMap),
   * 2. the Lagrangian advection of the interface points (see NarrowBandInterfacePoints),
   * 3. the determination of the new cut cells and stored cells; the signs of the candidate cells,
   *    which are not cut, are updated (cell_signs),
   * 4. at each update of the reference (in every time step without sub-cycling): the geometric
   *    redistancing with the penalty at the interface points (see
   *    NarrowBandContinuousReinitialization::redistance_geometric()),
   * 5. the closed-interface correction as a fallback, if the zero level set reaches the outer
   *    faces of the stored cells (see close_interface()),
   * 6. at each update of the reference: the insertion of new interface points into the gaps of
   *    the point set,
   * 7. optionally, the continuous level set, the normal vector and the curvature (see
   *    NarrowBandContinuousLevelSet).
   *
   * The advection velocity is prescribed by a function.
   *
   * The DoFHandlers are attached to the given ScratchData object, which is rebuilt whenever the
   * stored cells change. All DoFHandlers (band, cut and, optionally, the continuous fields) share
   * the same active FE indices, as required by MatrixFree for several hp-DoFHandlers.
   *
   * @note Only triangulations without hanging nodes and without periodic boundaries are
   * supported. The time step size has to satisfy the CFL condition such that the interface does
   * not leave the candidate cells within one time step (with sub-cycling: since the reference).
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
     * @brief Constructor.
     *
     * @param scratch_data Scratch data, to which the DoFHandlers and the quadrature rule are
     * attached. It is rebuilt whenever the narrow band changes. No other hp-DoFHandler may be
     * attached (except the DoFHandler of the continuous level set, which is attached by this
     * class), since MatrixFree requires the same active FE indices for all hp-DoFHandlers.
     * @param triangulation Triangulation.
     * @param narrow_band_data Parameters of the narrow-band method.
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
     * level-set field is interpolated onto the stored cells, optionally redistanced, and the
     * interface points are seeded on its zero level set.
     *
     * @param level_set_function Initial level-set function.
     * @param do_reinitialize Redistance the initial level-set field.
     * @param cellwise_level_set_function Optional level-set function, which is evaluated with the
     * cell and is interpolated onto the stored cells instead of @p level_set_function (the cut
     * cells and the signs of the other cells are still determined from @p level_set_function).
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
     */
    void
    advance_time_step(const number time, const number time_step);

    /**
     * @brief Level-set field on the stored cells (cut DoFHandler).
     */
    const VectorType &
    get_level_set() const;

    /**
     * @brief Level-set field on the stored and the candidate cells (band DoFHandler), evaluated by
     * the semi-Lagrangian advection.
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
     * @brief Signs (+1, -1) of the level set on the locally owned and ghost cells, which are not
     * cut, indexed by the active cell index (0: unknown, e.g., on the stored cells).
     */
    const std::vector<int> &
    get_cell_signs() const;

    /**
     * @brief Attach the level-set field on the stored cells ("level_set") and on the band
     * ("level_set_band") to the output. If enabled, the continuous level set ("level_set_cg"), the
     * normal vector ("normal") and the curvature ("curvature") are attached as well.
     *
     * @param prefix Prefix of the names of the output vectors (e.g., to avoid name collisions with
     * other output vectors).
     */
    void
    attach_output_vectors(GenericDataOut<dim, number> &data_out,
                          const std::string           &prefix = "") const;

    /**
     * @brief Restart: attach the cell-wise state of the narrow band to the triangulation, such
     * that it is written by the next call of Triangulation::save(). For each locally owned cell,
     * the flag of the stored cells, the active FE index of the band, the sign of the cell, the DoF
     * values of the level set on the stored cells and on the band and the interface points of the
     * cell are stored; with sub-cycling, also the flag, the sign and the level set of the
     * reference and the displacement of the characteristic map on the candidate cells of the
     * reference. The state, which is the same on all processes, is written by serialize().
     */
    void
    prepare_for_serialization();

    /**
     * @brief Restart: restore the state of the narrow band (instead of set_initial_condition())
     * after the triangulation has been loaded by Triangulation::load() from the files written
     * after prepare_for_serialization() and after the state, which is the same on all processes,
     * has been read by serialize(). The next time step continues exactly as the time step after
     * the one, in which the state was saved (with the same number of processes).
     */
    void
    deserialize();

    /**
     * @brief Restart: write or read the state of the narrow band, which is the same on all
     * processes (sub-cycling counters and time of the reference, the flag of the reference and
     * the interface points). It is written on one process and read on all processes before
     * deserialize().
     */
    template <class Archive>
    void
    serialize(Archive &ar, const unsigned int /*version*/)
    {
      // parameter, which determines the layout of the cell-wise data
      unsigned int degree = fe_degree;
      ar          &degree;
      AssertThrow(degree == fe_degree,
                  dealii::ExcMessage("The restart data was written with a different polynomial "
                                     "degree."));

      if constexpr (Archive::is_saving::value)
        update_restart_flags();

      ar  &time_reference;
      ar  &n_steps_since_reference;
      ar  &n_reference_updates;
      ar  &has_reference_on_restart;
      ar &*interface_points;
    }

  private:
    /**
     * @brief Distribute the DoFs of the cut and the band DoFHandler for the given stored cells
     * (and their vertex neighbors), rebuild the matrix-free data structures and reinitialize all
     * vectors.
     *
     * @param is_stored_cell Flags indexed by the active cell index, which are true for the locally
     * owned stored cells.
     */
    void
    setup_dof_system(const std::vector<bool> &is_stored_cell);

    /**
     * @brief The cells, on which the level set is stored: the cut cells and one layer of vertex
     * neighbors. If @p dof_handler_evaluation is given, the layer is restricted to its cells with
     * DoFs (the cells, on which the level set has been evaluated); a warning is printed for the
     * cells of the layer outside of them. The number of cut cells is stored for the band
     * statistics.
     */
    std::vector<bool>
    compute_stored_cells(const std::vector<bool>       &is_cut_cell,
                         const dealii::DoFHandler<dim> *dof_handler_evaluation);

    /**
     * @brief Geometric redistancing of the level set (see
     * NarrowBandContinuousReinitialization::redistance_geometric()): the level set of the stored
     * cells is interpolated into the continuous space, redistanced with the interface penalty at
     * the usable interface points (cells without usable points: zero level set of the evaluated
     * level set) and interpolated back.
     */
    void
    reinitialize();

    /**
     * @brief The minimum of s phi / h on the outer faces of the stored cells (s: sign of the
     * neighbor cell) is printed. If it is not positive, i.e., the zero level set reaches the outer
     * faces, the closed-interface correction is applied (see
     * NarrowBandContinuousReinitialization::close_interface()): the cells behind faces crossed by
     * the interface are added to the stored cells, and the level set of the remaining faces with
     * the wrong sign is lifted, such that the phases are watertight.
     */
    void
    close_interface();

    /**
     * @brief Update the signs of the locally owned candidate cells, which are not cut, from the
     * cell means of the level set on the band, and communicate the signs to the ghost cells. If
     * @p function is given, the signs of all locally owned cells are initialized from its values
     * at the cell centers.
     *
     * @param is_cut_cell Flags of the locally owned cut cells.
     * @param function Level-set function for the initialization (optional).
     * @param dof_handler_band Band DoFHandler of the evaluated level set.
     * @param level_set_band Evaluated level set on the band.
     */
    void
    update_cell_signs(const std::vector<bool>       &is_cut_cell,
                      const dealii::Function<dim>   *function,
                      const dealii::DoFHandler<dim> &dof_handler_band,
                      const VectorType              &level_set_band);

    /**
     * @brief Store the level set of the locally owned candidate cells (cells with DoFs of
     * @p dof_handler_candidates), which are not stored cells, in candidate_cell_values (for the
     * cells added by the closed-interface correction).
     */
    void
    store_candidate_cell_values(const dealii::DoFHandler<dim> &dof_handler_candidates,
                                const VectorType              &level_set_candidates,
                                const std::vector<bool>       &is_stored_cell);

    /**
     * @brief Return true with sub-cycling of the level-set update
     * (NarrowBandData::level_set_update_cfl > 0).
     */
    bool
    is_subcycling() const;

    /**
     * @brief Sub-cycling: store the current level set of the stored cells, the signs of the cells
     * and the time @p time as the reference, from which the level set of the following time steps
     * is evaluated, distribute the DoFs of its stored cells and candidate cells and reset the
     * characteristic map.
     */
    void
    set_reference(const number time);

    /**
     * @brief Restart: set the flag of the reference from the current state.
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
     * level-set field on the stored cells, if enabled.
     */
    void
    update_continuous_level_set();

    /// Scratch data.
    ScratchData<dim, dim, number> &scratch_data;

    /// Parameters of the narrow-band method.
    const NarrowBandData<number> &narrow_band_data;

    /// Polynomial degree of the level-set field.
    const unsigned int fe_degree;

    /// FE collections of the band and the cut DoFHandler.
    const dealii::hp::FECollection<dim> fe_collection_band;
    const dealii::hp::FECollection<dim> fe_collection_cut;

    /// DoFHandlers and (empty) constraints of the band and the stored cells.
    dealii::DoFHandler<dim>           dof_handler_band;
    dealii::DoFHandler<dim>           dof_handler_cut;
    dealii::AffineConstraints<number> constraints_band;
    dealii::AffineConstraints<number> constraints_cut;

    /// Indices of the DoFHandlers and the quadrature rule in the scratch data.
    unsigned int band_dof_idx;
    unsigned int cut_dof_idx;
    unsigned int quad_idx;

    /// Level-set field on the stored cells.
    VectorType level_set;

    /// Level-set field on the band, evaluated by the semi-Lagrangian advection.
    VectorType level_set_band;

    /// Advection velocity.
    std::shared_ptr<dealii::Function<dim>> velocity_function;

    /// Semi-Lagrangian advection.
    const NarrowBandSemiLagrangianAdvection<dim, number> semi_lagrangian_advection;

    /// Advected interface points (interface penalty term of the redistancing, subcell distance).
    std::unique_ptr<NarrowBandInterfacePoints<dim, number>> interface_points;

    /// Geometric redistancing and closed-interface correction in the continuous level set space.
    std::unique_ptr<NarrowBandContinuousReinitialization<dim, number>> continuous_reinitialization;

    /// Signs (+1, -1) of the level set on the locally owned and ghost cells, which are not cut,
    /// indexed by the active cell index (0: unknown). The sign of a cell only changes if the
    /// interface passes through it, i.e., the signs are updated on the candidate cells in each
    /// time step.
    std::vector<int> cell_signs;

    /// Closed-interface correction: level set of the semi-Lagrangian step on the locally owned
    /// candidate cells, which are not stored cells (indexed by the active cell index; empty
    /// vectors for the other cells), for the cells added to the stored cells behind open faces.
    std::vector<dealii::Vector<number>> candidate_cell_values;

    /// Number of cut cells among the stored cells (summed over all processes; band statistics).
    unsigned int n_cut_cells_of_stored_cells = 0;

    /// Sub-cycling (NarrowBandData::level_set_update_cfl): reference level set on its stored
    /// cells, level set evaluated from it on the candidate cells of the reference, signs of the
    /// cells at the reference time, reference time (NaN until the first time step), number of time
    /// steps since the reference and number of updates of the reference.
    dealii::DoFHandler<dim> dof_handler_cut_reference;
    dealii::DoFHandler<dim> dof_handler_band_reference;
    VectorType              level_set_reference;
    VectorType              level_set_band_reference;
    std::vector<int>        cell_signs_reference;
    number                  time_reference          = std::numeric_limits<number>::quiet_NaN();
    unsigned int            n_steps_since_reference = 0;
    unsigned int            n_reference_updates     = 0;

    /// Sub-cycling: displacement of the nodes of the candidate cells of the reference since the
    /// reference.
    std::unique_ptr<NarrowBandCharacteristicMap<dim, number>> characteristic_map;

    /// Restart: whether the reference of the sub-cycling is stored (see prepare_for_serialization()
    /// and serialize()).
    bool has_reference_on_restart = false;

    /// Continuous level set, normal vector and curvature on the cut cells (optional).
    std::unique_ptr<NarrowBandContinuousLevelSet<dim, number>> continuous_level_set;
  };
} // namespace MeltPoolDG::LevelSet

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria_base.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_tools.h>

#include <deal.II/non_matching/mesh_classifier.h>

#include <deal.II/numerics/vector_tools_interpolate.h>

#include <meltpooldg/core/exceptions.hpp>
#include <meltpooldg/level_set/narrow_band_level_set_operation.hpp>
#include <meltpooldg/level_set/narrow_band_utilities.hpp>
#include <meltpooldg/utilities/journal.hpp>
#include <meltpooldg/utilities/scoped_name.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>

namespace MeltPoolDG::LevelSet
{
  namespace
  {
    /**
     * Closed-interface correction: minimum of s phi on a lifted face relative to the cell size
     * (distance of the corrected interface from the face).
     */
    constexpr double closed_interface_offset = 0.01;

    /**
     * Throw an exception, if no process has a cut cell, i.e., if the interface has vanished
     * (e.g., a droplet smaller than a cell) or does not intersect the domain.
     */
    void
    check_cut_cells_exist(const std::vector<bool> &is_cut_cell, const MPI_Comm mpi_comm)
    {
      const unsigned int n_cut_cells = std::count(is_cut_cell.begin(), is_cut_cell.end(), true);
      AssertThrow(dealii::Utilities::MPI::sum(n_cut_cells, mpi_comm) > 0,
                  dealii::ExcMessage("The narrow band contains no cut cells: the interface has "
                                     "vanished or does not intersect the domain."));
    }

    /**
     * Restart: append the bytes of a value of a trivially copyable type to a buffer.
     */
    template <typename T>
    void
    append_bytes(std::vector<char> &buffer, const T &value)
    {
      const char *begin = reinterpret_cast<const char *>(&value);
      buffer.insert(buffer.end(), begin, begin + sizeof(T));
    }

    /**
     * Restart: append the number of values and the values to a buffer.
     */
    template <typename number>
    void
    append_values(std::vector<char> &buffer, const dealii::Vector<number> &values)
    {
      append_bytes(buffer, static_cast<std::uint32_t>(values.size()));
      for (const number value : values)
        append_bytes(buffer, value);
    }

    /**
     * Restart: read a value of a trivially copyable type from a buffer and advance the position.
     */
    template <typename T>
    T
    read_bytes(std::vector<char>::const_iterator      &position,
               const std::vector<char>::const_iterator end)
    {
      AssertThrow(end - position >= static_cast<std::ptrdiff_t>(sizeof(T)),
                  dealii::ExcMessage("The cell-wise restart data of the narrow band is invalid."));
      T value;
      std::memcpy(&value, &*position, sizeof(T));
      position += sizeof(T);
      return value;
    }

    /**
     * Restart: read the number of values and the values written by append_values().
     */
    template <typename number>
    std::vector<number>
    read_values(std::vector<char>::const_iterator      &position,
                const std::vector<char>::const_iterator end)
    {
      const auto          n_values = read_bytes<std::uint32_t>(position, end);
      std::vector<number> values(n_values);
      for (auto &value : values)
        value = read_bytes<number>(position, end);
      return values;
    }

    /**
     * Restart: set the DoF values of a cell from the restart data.
     */
    template <typename CellIteratorType, typename VectorType>
    void
    set_restart_values(const CellIteratorType                             &cell,
                       const std::vector<typename VectorType::value_type> &values,
                       VectorType                                         &vector)
    {
      AssertThrow(values.size() == cell->get_fe().n_dofs_per_cell(),
                  dealii::ExcMessage("The restart data does not match the DoFs of the narrow "
                                     "band."));
      if (values.empty())
        return;
      const dealii::Vector<typename VectorType::value_type> cell_values(values.begin(),
                                                                        values.end());
      cell->set_dof_values(cell_values, vector);
    }
  } // namespace


  template <int dim, typename number>
  NarrowBandLevelSetOperation<dim, number>::NarrowBandLevelSetOperation(
    ScratchData<dim, dim, number>                &scratch_data_in,
    const dealii::Triangulation<dim>             &triangulation,
    const NarrowBandData<number>                 &narrow_band_data_in,
    const unsigned int                            fe_degree_in,
    const std::shared_ptr<dealii::Function<dim>> &velocity_function,
    const NormalVectorData<number>               *normal_vector_data,
    const CurvatureData<number>                  *curvature_data)
    : scratch_data(scratch_data_in)
    , narrow_band_data(narrow_band_data_in)
    , fe_degree(fe_degree_in)
    , fe_collection_band(NarrowBand::create_layered_band_fe_collection<dim>(fe_degree_in))
    , fe_collection_cut(NarrowBand::create_layered_cut_fe_collection<dim>(fe_degree_in))
    , dof_handler_band(triangulation)
    , dof_handler_cut(triangulation)
    , band_dof_idx(
        scratch_data_in.attach_dof_handler_and_constraint(dof_handler_band, constraints_band))
    , cut_dof_idx(
        scratch_data_in.attach_dof_handler_and_constraint(dof_handler_cut, constraints_cut))
    , quad_idx(scratch_data_in.attach_quadrature(dealii::QGauss<dim>(fe_degree_in + 1)))
    , velocity_function(velocity_function)
    , semi_lagrangian_advection(scratch_data_in.get_pcout(1))
    , dof_handler_cut_reference(triangulation)
    , dof_handler_band_reference(triangulation)
  {
    narrow_band_data.check_input_parameters(fe_degree);

    const auto &points_data = narrow_band_data.advected_points;
    interface_points        = std::make_unique<NarrowBandInterfacePoints<dim, number>>(
      scratch_data.get_pcout(1),
      points_data.unresolved_distance,
      points_data.support_tolerance,
      points_data.merge_distance,
      points_data.patch_radius,
      // ghost points: all neighbors of the cells of the subcell distance (buffer plus unresolved
      // distance) and of the nearest points of the subcell distance, and the neighbors of the gap
      // interpolation
      std::max(points_data.unresolved_distance + points_data.subcell_buffer + 1.,
               points_data.gap_interpolation_distance + 1.));

    continuous_reinitialization =
      std::make_unique<NarrowBandContinuousReinitialization<dim, number>>(
        scratch_data.get_mapping(),
        triangulation,
        fe_degree,
        fe_collection_cut,
        scratch_data.get_pcout(1));

    if (is_subcycling())
      characteristic_map =
        std::make_unique<NarrowBandCharacteristicMap<dim, number>>(triangulation,
                                                                   fe_degree,
                                                                   scratch_data.get_pcout(1));

    // continuous level set on the cut cells: its DoFHandler is attached to the scratch data after
    // the band and the cut DoFHandler
    if (narrow_band_data.continuous_level_set.enable)
      {
        // default parameters: no damping (see NarrowBandContinuousLevelSet)
        NormalVectorData<number> default_normal_vector_data;
        CurvatureData<number>    default_curvature_data;
        default_normal_vector_data.filter_parameter = 0.;
        default_curvature_data.filter_parameter     = 0.;

        continuous_level_set = std::make_unique<NarrowBandContinuousLevelSet<dim, number>>(
          scratch_data,
          normal_vector_data != nullptr ? *normal_vector_data : default_normal_vector_data,
          curvature_data != nullptr ? *curvature_data : default_curvature_data,
          fe_collection_cut,
          fe_degree,
          cut_dof_idx,
          quad_idx);
      }
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::setup_dof_system(
    const std::vector<bool> &is_stored_cell)
  {
    ScopedName                 sc("narrow_band::setup_dof_system");
    dealii::TimerOutput::Scope scope(scratch_data.get_timer(), sc);

    {
      ScopedName                 sc_distribute("distribute_dofs");
      dealii::TimerOutput::Scope scope_distribute(scratch_data.get_timer(), sc_distribute);
      NarrowBand::distribute_dofs_layered(is_stored_cell,
                                          1,
                                          dof_handler_cut,
                                          fe_collection_cut,
                                          dof_handler_band,
                                          fe_collection_band);

      // continuous level set: same active FE indices as the cut DoFHandler
      if (continuous_level_set)
        continuous_level_set->distribute_dofs(dof_handler_cut);
    }

    ScopedName                 sc_build("matrix_free");
    dealii::TimerOutput::Scope scope_build(scratch_data.get_timer(), sc_build);

    // DG: no constraints
    constraints_band.clear();
    constraints_band.close();
    constraints_cut.clear();
    constraints_cut.close();

    // only cell integrals (continuous level set, normal vector and curvature)
    scratch_data.create_partitioning();
    scratch_data.build(false /*boundary face integrals*/,
                       false /*inner face integrals*/,
                       false /*normal vectors*/);

    // MatrixFree forms the cell batches according to the active FE indices of the first
    // hp-DoFHandler. Check that the cell batches are uniform with respect to both DoFHandlers.
    {
      const auto &matrix_free = scratch_data.get_matrix_free();
      for (unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
        {
          const unsigned int category_band = matrix_free.get_cell_category(cell, band_dof_idx);
          const unsigned int category_cut  = matrix_free.get_cell_category(cell, cut_dof_idx);
          for (unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(cell); ++v)
            AssertThrow(matrix_free.get_cell_iterator(cell, v, band_dof_idx)->active_fe_index() ==
                            category_band and
                          matrix_free.get_cell_iterator(cell, v, cut_dof_idx)->active_fe_index() ==
                            category_cut,
                        dealii::ExcMessage(
                          "The cell batches of MatrixFree are not uniform with respect "
                          "to the active FE indices of the narrow band. No other "
                          "hp-DoFHandler may be attached to the ScratchData object."));
        }
    }

    scratch_data.initialize_dof_vector(level_set, cut_dof_idx);
    scratch_data.initialize_dof_vector(level_set_band, band_dof_idx);

    if (continuous_level_set)
      continuous_level_set->reinit();
  }

  template <int dim, typename number>
  std::vector<bool>
  NarrowBandLevelSetOperation<dim, number>::compute_stored_cells(
    const std::vector<bool>       &is_cut_cell,
    const dealii::DoFHandler<dim> *dof_handler_evaluation)
  {
    const MPI_Comm mpi_comm = scratch_data.get_mpi_comm();
    n_cut_cells_of_stored_cells =
      dealii::Utilities::MPI::sum(static_cast<unsigned int>(
                                    std::count(is_cut_cell.begin(), is_cut_cell.end(), true)),
                                  mpi_comm);

    const auto                     &triangulation = dof_handler_cut.get_triangulation();
    const std::vector<unsigned int> layers =
      NarrowBand::compute_layers(triangulation, is_cut_cell, 1);

    std::vector<bool> is_stored_cell(is_cut_cell.size(), false);
    unsigned int      n_missing_cells = 0;
    for (const auto &cell : triangulation.active_cell_iterators())
      {
        const unsigned int index = cell->active_cell_index();
        if (not cell->is_locally_owned() or layers[index] == dealii::numbers::invalid_unsigned_int)
          continue;

        // cells of the layer without evaluated level set are not stored (the interface has moved
        // by more than one cell since the reference)
        if (layers[index] > 0 and dof_handler_evaluation != nullptr and
            cell->as_dof_handler_iterator(*dof_handler_evaluation)->get_fe().n_dofs_per_cell() == 0)
          {
            ++n_missing_cells;
            continue;
          }
        is_stored_cell[index] = true;
      }

    n_missing_cells = dealii::Utilities::MPI::sum(n_missing_cells, mpi_comm);
    if (n_missing_cells > 0)
      Journal::print_line(scratch_data.get_pcout(0),
                          "Warning: " + std::to_string(n_missing_cells) +
                            " cells of the level set layers without evaluated level set.",
                          "narrow_band");

    return is_stored_cell;
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::set_initial_condition(
    const dealii::Function<dim> &level_set_function,
    const bool                   do_reinitialize,
    const CellwiseFunction      &cellwise_level_set_function)
  {
    ScopedName                 sc("narrow_band::set_initial_condition");
    dealii::TimerOutput::Scope scope(scratch_data.get_timer(), sc);

    // 1) Determine the candidates of the cut cells from the analytical function. Note: the
    // MeshClassifier keeps a pointer to the element; thus, it must outlive the MeshClassifier.
    const dealii::FE_Q<dim>                  fe_classification(fe_degree);
    dealii::NonMatching::MeshClassifier<dim> mesh_classifier(dof_handler_band.get_triangulation(),
                                                             level_set_function,
                                                             fe_classification);
    mesh_classifier.reclassify();

    std::vector<bool> is_candidate(dof_handler_band.get_triangulation().n_active_cells(), false);
    for (const auto &cell : dof_handler_band.get_triangulation().active_cell_iterators())
      if (cell->is_locally_owned() and mesh_classifier.location_to_level_set(cell) ==
                                         dealii::NonMatching::LocationToLevelSet::intersected)
        is_candidate[cell->active_cell_index()] = true;

    setup_dof_system(is_candidate);

    // 2) Determine the cut cells from the interpolated level-set field on the band of the
    // candidates.
    dealii::VectorTools::interpolate(scratch_data.get_mapping(),
                                     dof_handler_band,
                                     level_set_function,
                                     level_set_band);

    const std::vector<bool> is_cut_cell =
      NarrowBand::compute_cut_cells(dof_handler_band, level_set_band, fe_degree);
    check_cut_cells_exist(is_cut_cell, scratch_data.get_mpi_comm());

    // the level set is stored on the cut cells and the layer (interpolated from the function)
    setup_dof_system(compute_stored_cells(is_cut_cell, nullptr));

    // signs of all cells from the initial level set
    update_cell_signs(is_cut_cell, &level_set_function, dof_handler_band, level_set_band);

    // 3) level-set field on the stored cells
    if (cellwise_level_set_function)
      {
        // interpolation cell by cell at the support points
        dealii::Vector<number> values;
        for (const auto &cell : dof_handler_cut.active_cell_iterators())
          {
            if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
              continue;

            const auto &unit_support_points = cell->get_fe().get_unit_support_points();
            values.reinit(unit_support_points.size());
            for (unsigned int i = 0; i < unit_support_points.size(); ++i)
              {
                const dealii::Point<dim> point =
                  scratch_data.get_mapping().transform_unit_to_real_cell(cell,
                                                                         unit_support_points[i]);
                values[i] = cellwise_level_set_function(*cell, point);
              }
            cell->set_dof_values(values, level_set);
          }
      }
    else
      dealii::VectorTools::interpolate(scratch_data.get_mapping(),
                                       dof_handler_cut,
                                       level_set_function,
                                       level_set);

    // level-set field on the band
    dealii::VectorTools::interpolate(scratch_data.get_mapping(),
                                     dof_handler_band,
                                     level_set_function,
                                     level_set_band);

    // closed-interface correction: level set on the candidate cells, which are not cut
    store_candidate_cell_values(dof_handler_band, level_set_band, is_cut_cell);

    if (do_reinitialize)
      reinitialize();

    close_interface();

    // interface points: seeding on the initial zero level set
    interface_points->seed(dof_handler_cut,
                           level_set,
                           narrow_band_data.advected_points.get_points_per_direction(fe_degree));

    // sub-cycling: the initial level set is the reference (its time is the time of the first time
    // step)
    if (is_subcycling())
      {
        n_reference_updates = 0;
        set_reference(std::numeric_limits<number>::quiet_NaN());
      }

    print_band_statistics();
    update_continuous_level_set();
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::advance_time_step(const number time,
                                                              const number time_step)
  {
    ScopedName                 sc("narrow_band::advance_time_step");
    dealii::TimerOutput::Scope scope(scratch_data.get_timer(), sc);

    velocity_function->set_time(time);

    // sub-cycling: the time of the initial reference is the time of the first time step
    if (is_subcycling() and std::isnan(time_reference))
      time_reference = time;

    // semi-Lagrangian advection: evaluation of the level set of the stored cells on the stored
    // and the candidate cells; with sub-cycling, of the reference level set on the candidate
    // cells of the reference (foot points at the time of the reference from the characteristic
    // map, which is composed with the backward characteristic of this time step)
    typename NarrowBandSemiLagrangianAdvection<dim, number>::Statistics sl_statistics;
    {
      ScopedName                 sc_advection("narrow_band::advection");
      dealii::TimerOutput::Scope scope_advection(scratch_data.get_timer(), sc_advection);

      level_set_band.zero_out_ghost_values();

      if (is_subcycling())
        {
          {
            ScopedName                 sc_map("characteristic_map");
            dealii::TimerOutput::Scope scope_map(scratch_data.get_timer(), sc_map);
            characteristic_map->advance(*velocity_function, time, time_step);
          }
          ScopedName                 sc_sl("semi_lagrangian");
          dealii::TimerOutput::Scope scope_sl(scratch_data.get_timer(), sc_sl);
          sl_statistics = semi_lagrangian_advection.advect(
            dof_handler_cut_reference,
            level_set_reference,
            dof_handler_band_reference,
            level_set_band_reference,
            cell_signs_reference,
            [&](const typename dealii::DoFHandler<dim>::active_cell_iterator &cell,
                const dealii::Point<dim>                                     &unit_point,
                const dealii::Point<dim>                                     &x) {
              return x - characteristic_map->displacement(cell, unit_point);
            });
        }
      else
        sl_statistics = semi_lagrangian_advection.advect(dof_handler_cut,
                                                         level_set,
                                                         dof_handler_band,
                                                         level_set_band,
                                                         cell_signs,
                                                         *velocity_function,
                                                         time,
                                                         time_step);
    }

    // interface points: Lagrangian tracking from t^n to t^{n+1}
    {
      ScopedName                 sc_points("narrow_band::points_advect");
      dealii::TimerOutput::Scope scope_points(scratch_data.get_timer(), sc_points);
      interface_points->advect(*velocity_function, time, time_step);
    }

    // new cut cells and stored cells, cell-wise transfer of the level-set values of the new
    // stored cells
    {
      ScopedName                 sc_band("narrow_band::update_band");
      dealii::TimerOutput::Scope scope_band(scratch_data.get_timer(), sc_band);

      // level set on the candidate cells (with sub-cycling: candidate cells of the reference)
      const dealii::DoFHandler<dim> &dof_handler_evaluation =
        is_subcycling() ? dof_handler_band_reference : dof_handler_band;
      const VectorType &level_set_evaluation =
        is_subcycling() ? level_set_band_reference : level_set_band;

      const std::vector<bool> is_cut_cell =
        NarrowBand::compute_cut_cells(dof_handler_evaluation, level_set_evaluation, fe_degree);
      check_cut_cells_exist(is_cut_cell, scratch_data.get_mpi_comm());

      // cells, on which the level set is stored (cut cells and the layer of vertex neighbors
      // within the evaluated cells)
      const std::vector<bool> is_stored_cell =
        compute_stored_cells(is_cut_cell, &dof_handler_evaluation);

      // closed-interface correction: level set on the candidate cells, which are not stored
      // (cells, into which the redistancing may move the interface)
      store_candidate_cell_values(dof_handler_evaluation, level_set_evaluation, is_stored_cell);

      // interface points: assignment to the cells, repair of the point set
      {
        ScopedName                 sc_locate("narrow_band::points_locate");
        dealii::TimerOutput::Scope scope_locate(scratch_data.get_timer(), sc_locate);
        interface_points->locate(dof_handler_evaluation,
                                 level_set_evaluation,
                                 narrow_band_data.advected_points.get_points_per_direction(
                                   fe_degree),
                                 is_cut_cell);
      }

      // signs of the candidate cells, which are not cut at t^{n+1} (with sub-cycling: of the
      // candidate cells of the reference, all other cells keep the signs of the reference)
      if (is_subcycling())
        cell_signs = cell_signs_reference;
      update_cell_signs(is_cut_cell, nullptr, dof_handler_evaluation, level_set_evaluation);

      // diagnostics: new cut cells, whose interface is not connected to the previous interface
      // Note: the output stream is only active on the root process; the decision has to be
      // taken by all processes.
      if (dealii::Utilities::MPI::logical_or(scratch_data.get_pcout(1).is_active(),
                                             scratch_data.get_mpi_comm()))
        {
          const auto [n_new_cut_cells, n_unconnected_cut_cells] = NarrowBand::count_new_cut_cells(
            scratch_data.get_mapping(), dof_handler_evaluation, level_set_evaluation, is_cut_cell);
          if (n_new_cut_cells > 0)
            Journal::print_line(scratch_data.get_pcout(1),
                                "new cut cells: " + std::to_string(n_new_cut_cells) + " (" +
                                  std::to_string(n_unconnected_cut_cells) +
                                  " not connected to the previous interface)",
                                "narrow_band");
        }

      // The DoF system is only rebuilt if the stored cells have changed on any process.
      bool stored_cells_changed = false;
      for (const auto &cell : dof_handler_band.active_cell_iterators())
        if (cell->is_locally_owned() and
            is_stored_cell[cell->active_cell_index()] !=
              (cell->active_fe_index() == NarrowBand::ActiveFEIndex::cut))
          {
            stored_cells_changed = true;
            break;
          }
      stored_cells_changed =
        dealii::Utilities::MPI::logical_or(stored_cells_changed, scratch_data.get_mpi_comm());

      level_set.zero_out_ghost_values();

      if (stored_cells_changed or is_subcycling())
        {
          const auto stored_cell_values = NarrowBand::extract_cell_values(dof_handler_evaluation,
                                                                          level_set_evaluation,
                                                                          is_stored_cell);

          if (stored_cells_changed)
            setup_dof_system(is_stored_cell);

          NarrowBand::set_cell_values(dof_handler_cut, stored_cell_values, level_set);

          // sub-cycling: level set on the band (output) from the candidate cells of the reference
          if (is_subcycling())
            {
              level_set_band.zero_out_ghost_values();
              level_set_band = 0.;
              NarrowBand::copy_common_cell_values(dof_handler_band_reference,
                                                  level_set_band_reference,
                                                  dof_handler_band,
                                                  level_set_band);
            }
        }
      else
        NarrowBand::copy_cut_cell_values(dof_handler_band,
                                         level_set_band,
                                         dof_handler_cut,
                                         level_set);
    }

    // sub-cycling: update of the reference (redistancing, insertion of new points), once the
    // displacement since the reference exceeds the threshold; otherwise, the level set of this
    // time step is only evaluated from the reference
    const bool update_reference = not is_subcycling() or sl_statistics.max_displacement >=
                                                           narrow_band_data.level_set_update_cfl;

    // geometric redistancing at each update of the reference
    if (update_reference)
      {
        std::ostringstream str;
        str << "eikonal error on cut cells: " << std::scientific << std::setprecision(4)
            << NarrowBand::compute_eikonal_error(scratch_data.get_mapping(),
                                                 dof_handler_cut,
                                                 level_set);

        reinitialize();

        str << " -> "
            << NarrowBand::compute_eikonal_error(scratch_data.get_mapping(),
                                                 dof_handler_cut,
                                                 level_set)
            << " (reinitialized)";
        Journal::print_line(scratch_data.get_pcout(1), str.str(), "narrow_band");
      }

    close_interface();

    // interface points: new points in the gaps of the point set (gap interpolation, supported by
    // the final level set of the stored cells)
    if (update_reference)
      {
        ScopedName                 sc_insert("narrow_band::points_insert");
        dealii::TimerOutput::Scope scope_insert(scratch_data.get_timer(), sc_insert);
        level_set.zero_out_ghost_values();

        const auto &points_data = narrow_band_data.advected_points;
        interface_points->insert_points(dof_handler_cut,
                                        level_set,
                                        dof_handler_band,
                                        points_data.get_points_per_direction(fe_degree),
                                        points_data.gap_interpolation_distance,
                                        points_data.gap_interpolation_max_angle);
      }

    // sub-cycling: new reference or evaluation from the reference
    if (is_subcycling())
      {
        std::ostringstream str;
        str << "sub-cycling: displacement since the reference " << std::scientific
            << std::setprecision(2) << sl_statistics.max_displacement << " h ("
            << n_steps_since_reference + 1 << " time steps)";
        if (update_reference)
          {
            str << ", update of the reference";
            ++n_reference_updates;
            set_reference(time + time_step);
          }
        else
          ++n_steps_since_reference;
        Journal::print_line(scratch_data.get_pcout(1), str.str(), "narrow_band");
      }

    print_band_statistics();

    // continuous level set, normal vector and curvature
    update_continuous_level_set();
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::reinitialize()
  {
    ScopedName                 sc("narrow_band::reinitialize");
    dealii::TimerOutput::Scope scope(scratch_data.get_timer(), sc);

    auto &cg = *continuous_reinitialization;

    level_set.zero_out_ghost_values();
    cg.distribute_dofs(dof_handler_cut);
    cg.interpolate_from_discontinuous(dof_handler_cut, level_set);

    // interface penalty term: usable interface points (cut cells without usable points: zero
    // level set of the evaluated level set)
    typename NarrowBandContinuousReinitialization<dim, number>::SurfaceQuadratureFunction
      surface_quadrature_function;
    if (interface_points->is_located())
      surface_quadrature_function =
        [this](const typename dealii::Triangulation<dim>::cell_iterator &cell) {
          return interface_points->get_surface_quadrature(cell);
        };

    // geometric redistancing: one projection of the signed distance with the penalty at the
    // points (the subcell distance is part of the projection)
    ScopedName                 sc_geometric("geometric_redistancing");
    dealii::TimerOutput::Scope scope_geometric(scratch_data.get_timer(), sc_geometric);
    const auto                 statistics =
      cg.redistance_geometric(surface_quadrature_function,
                              interface_points->is_located() ? interface_points.get() : nullptr,
                              dof_handler_cut,
                              level_set,
                              narrow_band_data.continuous_reinitialization.penalty,
                              narrow_band_data.continuous_reinitialization.sign_margin,
                              narrow_band_data.advected_points.subcell_buffer,
                              narrow_band_data.advected_points.subcell_subdivisions);
    scope_geometric.stop();

    std::ostringstream str;
    str << "geometric reinitialization: " << statistics.n_dofs << " DoFs, " << statistics.n_cells
        << " cells, " << statistics.n_subcell_cells << " subcell cells ("
        << statistics.n_rejected_subcell_cells << " rejected), " << statistics.n_blended_cells
        << " blended cells (" << statistics.n_sign_rounds << " rounds), max. change "
        << std::scientific << std::setprecision(2) << statistics.max_change
        << " h, max. |phi| at the points " << statistics.max_point_value
        << " h (evaluated level set " << statistics.max_point_value_evaluated
        << " h), max. search iterations " << statistics.max_search_iterations;
    if (statistics.n_points_without_interface > 0)
      str << ", " << statistics.n_points_without_interface << " points without interface";
    Journal::print_line(scratch_data.get_pcout(1), str.str(), "narrow_band");

    cg.interpolate_to_discontinuous(dof_handler_cut, level_set);
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::close_interface()
  {
    // margin of the level set on the outer faces of the stored cells (the zero level set must not
    // reach them); if it does (margin <= 0, e.g., where the cut-cell detection has missed a small
    // piece of the interface or the redistancing has moved the interface by about one cell), the
    // closed-interface correction is applied in this time step, so that the phases are watertight
    // by construction
    {
      const double margin =
        NarrowBand::compute_band_boundary_margin(dof_handler_cut, level_set, cell_signs);
      std::ostringstream str;
      str << "level set layers: min s phi on the outer faces " << std::scientific
          << std::setprecision(2) << margin << " h";
      Journal::print_line(scratch_data.get_pcout(1), str.str(), "narrow_band");
      if (margin > 0.)
        return;
      Journal::print_line(scratch_data.get_pcout(0),
                          "Warning: the zero level set reaches the outer faces of the level "
                          "set layers (min s phi " +
                            std::to_string(margin) + " h); closed-interface correction applied.",
                          "narrow_band");
    }

    ScopedName                 sc("narrow_band::close_interface");
    dealii::TimerOutput::Scope scope(scratch_data.get_timer(), sc);

    auto          &cg            = *continuous_reinitialization;
    const auto    &triangulation = dof_handler_cut.get_triangulation();
    const MPI_Comm mpi_comm      = scratch_data.get_mpi_comm();

    level_set.zero_out_ghost_values();
    cg.distribute_dofs(dof_handler_cut);
    cg.interpolate_from_discontinuous(dof_handler_cut, level_set);

    // activation: the cells, which are not stored, behind faces crossed by the interface are
    // added to the stored cells (the redistancing has moved the interface into them); the nodes
    // shared with the stored cells keep their values, the other nodes take the level set of the
    // semi-Lagrangian step (at most two layers of cells)
    unsigned int n_activated_cells = 0;
    if (candidate_cell_values.size() == triangulation.n_active_cells())
      for (unsigned int round = 0; round < 2; ++round)
        {
          // cells behind open faces of all processes (CellIds in binary form; the value type of
          // the binary representation depends on the deal.II version: unsigned int up to 9.7,
          // std::uint64_t afterwards, where the child indices are stored in the upper 32 bits)
          using BinaryValue = typename dealii::CellId::binary_type::value_type;
          std::vector<BinaryValue> local_ids;
          for (const auto &id : cg.find_cells_behind_open_faces(cell_signs))
            for (const auto value : id.template to_binary<dim>())
              local_ids.push_back(value);

          std::vector<bool> is_stored_cell(triangulation.n_active_cells(), false);
          for (const auto &cell : dof_handler_cut.active_cell_iterators())
            if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
              is_stored_cell[cell->active_cell_index()] = true;
          const std::vector<bool> is_old_stored_cell = is_stored_cell;

          // locally owned candidate cells, which are not stored (only these cells can be added)
          std::map<dealii::CellId, unsigned int> candidates;
          for (const auto &cell : dof_handler_cut.active_cell_iterators())
            if (cell->is_locally_owned() and not is_stored_cell[cell->active_cell_index()] and
                candidate_cell_values[cell->active_cell_index()].size() > 0)
              candidates.emplace(cell->id(), cell->active_cell_index());

          unsigned int n_cells = 0;
          for (const auto &ids : dealii::Utilities::MPI::all_gather(mpi_comm, local_ids))
            for (std::size_t k = 0; k < ids.size();
                 k += std::tuple_size_v<typename dealii::CellId::binary_type>)
              {
                typename dealii::CellId::binary_type binary;
                std::copy(ids.begin() + k, ids.begin() + k + binary.size(), binary.begin());
                const auto candidate = candidates.find(dealii::CellId(binary));
                if (candidate != candidates.end() and not is_stored_cell[candidate->second])
                  {
                    is_stored_cell[candidate->second] = true;
                    ++n_cells;
                  }
              }
          n_cells = dealii::Utilities::MPI::sum(n_cells, mpi_comm);
          if (n_cells == 0)
            break;
          n_activated_cells += n_cells;

          // level set of the enlarged set of stored cells
          auto cell_values =
            NarrowBand::extract_cell_values(dof_handler_cut, level_set, is_stored_cell);
          for (unsigned int index = 0; index < is_stored_cell.size(); ++index)
            if (is_stored_cell[index] and not is_old_stored_cell[index])
              {
                cell_values[index] = candidate_cell_values[index];
                candidate_cell_values[index].reinit(0);
              }

          setup_dof_system(is_stored_cell);
          NarrowBand::set_cell_values(dof_handler_cut, cell_values, level_set);

          cg.distribute_dofs(dof_handler_cut);
          cg.interpolate_from_discontinuous(dof_handler_cut, level_set, &is_old_stored_cell);
        }

    // remaining open faces: lift
    const auto statistics = cg.close_interface(cell_signs, closed_interface_offset);

    cg.interpolate_to_discontinuous(dof_handler_cut, level_set);

    std::ostringstream str;
    str << "closed interface: " << statistics.n_faces << " faces to cells, which are not cut, "
        << n_activated_cells << " cells added, " << statistics.n_lifted_faces
        << " lifted faces, max correction " << std::scientific << std::setprecision(2)
        << statistics.max_correction << " h";
    if (statistics.n_conflicting_dofs + statistics.n_open_faces > 0)
      str << ", " << statistics.n_conflicting_dofs << " nodes between faces of opposite signs, "
          << statistics.n_open_faces << " open faces";
    Journal::print_line(scratch_data.get_pcout(0), str.str(), "narrow_band");

    const double margin =
      NarrowBand::compute_band_boundary_margin(dof_handler_cut, level_set, cell_signs);
    std::ostringstream str_margin;
    str_margin << "level set layers: min s phi on the outer faces after the correction "
               << std::scientific << std::setprecision(2) << margin << " h";
    Journal::print_line(scratch_data.get_pcout(0), str_margin.str(), "narrow_band");
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::update_cell_signs(
    const std::vector<bool>       &is_cut_cell,
    const dealii::Function<dim>   *function,
    const dealii::DoFHandler<dim> &dof_handler_band,
    const VectorType              &level_set_band)
  {
    const auto &triangulation = dof_handler_band.get_triangulation();
    AssertDimension(is_cut_cell.size(), triangulation.n_active_cells());

    if (function != nullptr or cell_signs.size() != triangulation.n_active_cells())
      cell_signs.assign(triangulation.n_active_cells(), 0);

    const auto sign = [](const number value) { return value > 0. ? 1 : (value < 0. ? -1 : 0); };

    if (function != nullptr)
      {
        // initialization of all locally owned cells
        for (const auto &cell : triangulation.active_cell_iterators())
          if (cell->is_locally_owned())
            cell_signs[cell->active_cell_index()] = sign(function->value(cell->center()));
      }
    else
      {
        // candidate cells (band), which are not cut: sign of the mean of the nodal values
        dealii::Vector<number> values;
        for (const auto &cell : dof_handler_band.active_cell_iterators())
          {
            if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0 or
                is_cut_cell[cell->active_cell_index()])
              continue;

            values.reinit(cell->get_fe().n_dofs_per_cell());
            cell->get_dof_values(level_set_band, values);
            number mean = 0.;
            for (const auto value : values)
              mean += value;
            if (const int s = sign(mean); s != 0)
              cell_signs[cell->active_cell_index()] = s;
          }
      }

    // communicate the signs of the locally owned cells to the ghost cells
    exchange_cell_signs(cell_signs);
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::exchange_cell_signs(std::vector<int> &signs) const
  {
    const auto &triangulation = dof_handler_cut.get_triangulation();
    AssertDimension(signs.size(), triangulation.n_active_cells());

    if (dynamic_cast<const dealii::parallel::TriangulationBase<dim> *>(&triangulation) != nullptr)
      dealii::GridTools::exchange_cell_data_to_ghosts<int, dealii::Triangulation<dim>>(
        triangulation,
        [&](const typename dealii::Triangulation<dim>::active_cell_iterator &cell)
          -> std::optional<int> { return signs[cell->active_cell_index()]; },
        [&](const typename dealii::Triangulation<dim>::active_cell_iterator &cell, const int &s) {
          signs[cell->active_cell_index()] = s;
        });
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::store_candidate_cell_values(
    const dealii::DoFHandler<dim> &dof_handler_candidates,
    const VectorType              &level_set_candidates,
    const std::vector<bool>       &is_stored_cell)
  {
    std::vector<bool> is_candidate(is_stored_cell.size(), false);
    for (const auto &cell : dof_handler_candidates.active_cell_iterators())
      if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0 and
          not is_stored_cell[cell->active_cell_index()])
        is_candidate[cell->active_cell_index()] = true;

    candidate_cell_values =
      NarrowBand::extract_cell_values(dof_handler_candidates, level_set_candidates, is_candidate);
  }

  template <int dim, typename number>
  bool
  NarrowBandLevelSetOperation<dim, number>::is_subcycling() const
  {
    return narrow_band_data.level_set_update_cfl > 0.;
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::set_reference(const number time)
  {
    ScopedName                 sc("narrow_band::set_reference");
    dealii::TimerOutput::Scope scope(scratch_data.get_timer(), sc);

    // stored cells of the current level set and their candidate cells
    std::vector<bool> is_stored_cell(dof_handler_cut.get_triangulation().n_active_cells(), false);
    for (const auto &cell : dof_handler_cut.active_cell_iterators())
      if (cell->is_locally_owned() and cell->get_fe().n_dofs_per_cell() > 0)
        is_stored_cell[cell->active_cell_index()] = true;

    NarrowBand::distribute_dofs_layered(is_stored_cell,
                                        1,
                                        dof_handler_cut_reference,
                                        fe_collection_cut,
                                        dof_handler_band_reference,
                                        fe_collection_band);

    const MPI_Comm mpi_comm = scratch_data.get_mpi_comm();
    level_set_reference.reinit(dof_handler_cut_reference.locally_owned_dofs(),
                               dealii::DoFTools::extract_locally_relevant_dofs(
                                 dof_handler_cut_reference),
                               mpi_comm);
    level_set_band_reference.reinit(dof_handler_band_reference.locally_owned_dofs(),
                                    dealii::DoFTools::extract_locally_relevant_dofs(
                                      dof_handler_band_reference),
                                    mpi_comm);

    NarrowBand::copy_common_cell_values(dof_handler_cut,
                                        level_set,
                                        dof_handler_cut_reference,
                                        level_set_reference);

    cell_signs_reference    = cell_signs;
    time_reference          = time;
    n_steps_since_reference = 0;

    // characteristic map: identity on the candidate cells of the reference
    characteristic_map->reset(dof_handler_band_reference);
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::print_band_statistics() const
  {
    const unsigned int n_stored_cells =
      NarrowBand::n_cells_with_active_fe_index(dof_handler_band, NarrowBand::cut);

    std::ostringstream str;
    str << "narrow band: " << std::setw(6) << n_stored_cells << " cut cells ("
        << n_cut_cells_of_stored_cells << " cut, " << n_stored_cells - n_cut_cells_of_stored_cells
        << " layer cells), " << std::setw(6)
        << NarrowBand::n_cells_with_active_fe_index(dof_handler_band, NarrowBand::neighbor)
        << " candidate cells, " << std::setw(8) << dof_handler_band.n_dofs() << " DoFs";

    Journal::print_line(scratch_data.get_pcout(1), str.str(), "narrow_band");
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::update_continuous_level_set()
  {
    if (continuous_level_set)
      continuous_level_set->compute(level_set);
  }

  template <int dim, typename number>
  const NarrowBandContinuousLevelSet<dim, number> *
  NarrowBandLevelSetOperation<dim, number>::get_continuous_level_set() const
  {
    return continuous_level_set.get();
  }

  template <int dim, typename number>
  const typename NarrowBandLevelSetOperation<dim, number>::VectorType &
  NarrowBandLevelSetOperation<dim, number>::get_level_set() const
  {
    return level_set;
  }

  template <int dim, typename number>
  const typename NarrowBandLevelSetOperation<dim, number>::VectorType &
  NarrowBandLevelSetOperation<dim, number>::get_level_set_band() const
  {
    return level_set_band;
  }

  template <int dim, typename number>
  const dealii::DoFHandler<dim> &
  NarrowBandLevelSetOperation<dim, number>::get_dof_handler_cut() const
  {
    return dof_handler_cut;
  }

  template <int dim, typename number>
  const dealii::DoFHandler<dim> &
  NarrowBandLevelSetOperation<dim, number>::get_dof_handler_band() const
  {
    return dof_handler_band;
  }

  template <int dim, typename number>
  const std::vector<int> &
  NarrowBandLevelSetOperation<dim, number>::get_cell_signs() const
  {
    return cell_signs;
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::attach_output_vectors(
    GenericDataOut<dim, number> &data_out,
    const std::string           &prefix) const
  {
    level_set.update_ghost_values();
    data_out.add_data_vector(dof_handler_cut, level_set, prefix + "level_set");

    level_set_band.update_ghost_values();
    data_out.add_data_vector(dof_handler_band, level_set_band, prefix + "level_set_band");

    if (continuous_level_set)
      continuous_level_set->attach_output_vectors(data_out, prefix);
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::update_restart_flags()
  {
    has_reference_on_restart = is_subcycling() and dof_handler_cut_reference.has_active_dofs();
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::prepare_for_serialization()
  {
    update_restart_flags();

    // interface points: owned points of the locally owned cells
    interface_points->prepare_for_serialization(dof_handler_cut.get_triangulation());

    // Note: the callback is called by Triangulation::save() for each locally owned cell.
    auto &triangulation =
      const_cast<dealii::Triangulation<dim> &>(dof_handler_cut.get_triangulation());
    triangulation.register_data_attach(
      [this](const typename dealii::Triangulation<dim>::cell_iterator &cell,
             const dealii::CellStatus                                  status) {
        AssertThrow(status == dealii::CellStatus::cell_will_persist, dealii::ExcNotImplemented());

        const unsigned int index     = cell->active_cell_index();
        const auto         cell_cut  = cell->as_dof_handler_iterator(dof_handler_cut);
        const auto         cell_band = cell->as_dof_handler_iterator(dof_handler_band);
        const bool         is_stored = cell_cut->get_fe().n_dofs_per_cell() > 0;
        const bool         is_reference =
          has_reference_on_restart and
          cell->as_dof_handler_iterator(dof_handler_cut_reference)->get_fe().n_dofs_per_cell() > 0;

        std::uint8_t flags = 0;
        if (is_stored)
          flags |= 1;
        if (is_reference)
          flags |= 2;

        std::vector<char> buffer;
        append_bytes(buffer, flags);
        append_bytes(buffer, static_cast<std::int8_t>(cell_signs[index]));
        append_bytes(buffer,
                     static_cast<std::int8_t>(
                       has_reference_on_restart ? cell_signs_reference[index] : 0));
        append_bytes(buffer, static_cast<std::uint8_t>(cell_band->active_fe_index()));

        dealii::Vector<number> values;
        const auto             append_cell_values = [&](const auto &dof_cell, const VectorType &v) {
          values.reinit(dof_cell->get_fe().n_dofs_per_cell());
          if (values.size() > 0)
            dof_cell->get_dof_values(v, values);
          append_values(buffer, values);
        };

        append_cell_values(cell_cut, level_set);
        append_cell_values(cell_band, level_set_band);
        if (has_reference_on_restart)
          {
            append_cell_values(cell->as_dof_handler_iterator(dof_handler_cut_reference),
                               level_set_reference);

            // characteristic map: displacement on the candidate cells of the reference
            const std::vector<number> map_values = characteristic_map->get_cell_values(cell);
            append_values(buffer, dealii::Vector<number>(map_values.begin(), map_values.end()));
          }

        // interface points of the cell (owned by this process)
        const std::vector<double> point_data = interface_points->get_restart_data(cell);
        append_values(buffer, dealii::Vector<number>(point_data.begin(), point_data.end()));

        return buffer;
      },
      /*returns_variable_size_data=*/true);
  }

  template <int dim, typename number>
  void
  NarrowBandLevelSetOperation<dim, number>::deserialize()
  {
    ScopedName                 sc("narrow_band::deserialize");
    dealii::TimerOutput::Scope scope(scratch_data.get_timer(), sc);

    auto &triangulation =
      const_cast<dealii::Triangulation<dim> &>(dof_handler_cut.get_triangulation());
    const unsigned int n_cells = triangulation.n_active_cells();

    // cell-wise data of the locally owned cells
    std::vector<bool>                is_stored_cell(n_cells, false);
    std::vector<bool>                is_reference(n_cells, false);
    std::vector<int>                 signs(n_cells, 0);
    std::vector<int>                 signs_reference(n_cells, 0);
    std::vector<unsigned int>        band_fe_indices(n_cells, 0);
    std::vector<std::vector<number>> cut_values(n_cells);
    std::vector<std::vector<number>> band_values(n_cells);
    std::vector<std::vector<number>> reference_values(n_cells);
    std::vector<std::vector<number>> map_values(n_cells);

    // Note: the handle is obtained by registering the data as in prepare_for_serialization().
    const unsigned int handle = triangulation.register_data_attach(
      [](const typename dealii::Triangulation<dim>::cell_iterator &, const dealii::CellStatus) {
        return std::vector<char>();
      },
      /*returns_variable_size_data=*/true);
    triangulation.notify_ready_to_unpack(
      handle,
      [&](const typename dealii::Triangulation<dim>::cell_iterator       &cell,
          const dealii::CellStatus                                        status,
          const boost::iterator_range<std::vector<char>::const_iterator> &data) {
        AssertThrow(status == dealii::CellStatus::cell_will_persist, dealii::ExcNotImplemented());

        const unsigned int index    = cell->active_cell_index();
        auto               position = data.begin();
        const auto         end      = data.end();

        const auto flags       = read_bytes<std::uint8_t>(position, end);
        is_stored_cell[index]  = (flags & 1) != 0;
        is_reference[index]    = (flags & 2) != 0;
        signs[index]           = read_bytes<std::int8_t>(position, end);
        signs_reference[index] = read_bytes<std::int8_t>(position, end);
        band_fe_indices[index] = read_bytes<std::uint8_t>(position, end);

        cut_values[index]  = read_values<number>(position, end);
        band_values[index] = read_values<number>(position, end);
        if (has_reference_on_restart)
          {
            reference_values[index] = read_values<number>(position, end);
            map_values[index]       = read_values<number>(position, end);
          }

        // interface points of the cell
        const auto point_data = read_values<number>(position, end);
        interface_points->add_restart_data(
          std::vector<double>(point_data.begin(), point_data.end()));
      });
    interface_points->finish_restart();

    // DoF system of the restored stored cells and band
    setup_dof_system(is_stored_cell);

    unsigned int n_band_mismatches = 0;
    for (const auto &cell : dof_handler_band.active_cell_iterators())
      if (cell->is_locally_owned() and
          cell->active_fe_index() != band_fe_indices[cell->active_cell_index()])
        ++n_band_mismatches;
    AssertThrow(dealii::Utilities::MPI::sum(n_band_mismatches, scratch_data.get_mpi_comm()) == 0,
                dealii::ExcMessage("The band of the restart data could not be restored."));

    // DoF values of the stored cells and the band
    for (const auto &cell : dof_handler_cut.active_cell_iterators())
      {
        if (not cell->is_locally_owned())
          continue;
        const unsigned int index = cell->active_cell_index();
        set_restart_values(cell, cut_values[index], level_set);
        set_restart_values(cell->as_dof_handler_iterator(dof_handler_band),
                           band_values[index],
                           level_set_band);
      }

    // signs of the cells, which are not cut
    cell_signs = signs;
    exchange_cell_signs(cell_signs);

    // sub-cycling: reference (or a new reference, if the restart data has none)
    if (is_subcycling())
      {
        if (has_reference_on_restart)
          {
            NarrowBand::distribute_dofs_layered(is_reference,
                                                1,
                                                dof_handler_cut_reference,
                                                fe_collection_cut,
                                                dof_handler_band_reference,
                                                fe_collection_band);

            const MPI_Comm mpi_comm = scratch_data.get_mpi_comm();
            level_set_reference.reinit(dof_handler_cut_reference.locally_owned_dofs(),
                                       dealii::DoFTools::extract_locally_relevant_dofs(
                                         dof_handler_cut_reference),
                                       mpi_comm);
            level_set_band_reference.reinit(dof_handler_band_reference.locally_owned_dofs(),
                                            dealii::DoFTools::extract_locally_relevant_dofs(
                                              dof_handler_band_reference),
                                            mpi_comm);
            for (const auto &cell : dof_handler_cut_reference.active_cell_iterators())
              if (cell->is_locally_owned())
                set_restart_values(cell,
                                   reference_values[cell->active_cell_index()],
                                   level_set_reference);

            cell_signs_reference = signs_reference;
            exchange_cell_signs(cell_signs_reference);

            // characteristic map: displacement since the reference (zero, if the reference has
            // been updated in the time step, in which the state was saved)
            characteristic_map->reset(dof_handler_band_reference);
            for (const auto &cell : dof_handler_band_reference.active_cell_iterators())
              if (cell->is_locally_owned() and not map_values[cell->active_cell_index()].empty())
                characteristic_map->set_cell_values(cell, map_values[cell->active_cell_index()]);
            characteristic_map->finish_set_cell_values();
          }
        else
          set_reference(std::numeric_limits<number>::quiet_NaN());
      }

    candidate_cell_values.clear();

    Journal::print_line(scratch_data.get_pcout(1),
                        "restart: state of the narrow band restored",
                        "narrow_band");
    print_band_statistics();
    update_continuous_level_set();
  }

  template class NarrowBandLevelSetOperation<1, double>;
  template class NarrowBandLevelSetOperation<2, double>;
  template class NarrowBandLevelSetOperation<3, double>;
} // namespace MeltPoolDG::LevelSet

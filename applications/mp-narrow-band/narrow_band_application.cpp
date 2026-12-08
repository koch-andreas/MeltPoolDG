#include "narrow_band_application.hpp"

#include <deal.II/base/mpi.h>
#include <deal.II/base/utilities.h>

#include <meltpooldg/post_processing/generic_data_out.hpp>
#include <meltpooldg/utilities/fe_util.hpp>
#include <meltpooldg/utilities/journal.hpp>
#include <meltpooldg/utilities/scoped_name.hpp>

#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/serialization/string.hpp>
#include <boost/serialization/utility.hpp>
#include <boost/serialization/vector.hpp>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace MeltPoolDG::LevelSet
{
  template <int dim, typename number>
  void
  NarrowBandApplication<dim, number>::run()
  {
    initialize();

    ScopedName                 sc("run");
    dealii::TimerOutput::Scope scope(scratch_data->get_timer(), sc);

    bool stop = false;
    while (not time_iterator->is_finished() and not stop)
      {
        const number time_step = time_iterator->compute_next_time_increment();
        time_iterator->print_me(scratch_data->get_pcout(1));

        // time at the beginning of the time step
        const number time = time_iterator->get_current_time() - time_step;

        narrow_band_operation->advance_time_step(time, time_step);

        output_results(time_iterator->get_current_time_step_number(),
                       time_iterator->get_current_time(),
                       time_iterator->is_finished());

        // restart: the decisions of the root process (wall-clock times) are taken by all
        // processes
        if (restart_monitor and param.restart.save >= 0)
          {
            const MPI_Comm mpi_comm = scratch_data->get_mpi_comm();
            bool           save     = restart_monitor->do_save();
            bool           wall_time_reached =
              param.max_wall_time > 0. and elapsed_wall_time() >= param.max_wall_time;
            save              = dealii::Utilities::MPI::broadcast(mpi_comm, save, 0);
            wall_time_reached = dealii::Utilities::MPI::broadcast(mpi_comm, wall_time_reached, 0);

            if (save or wall_time_reached or time_iterator->is_finished())
              save_restart();

            if (wall_time_reached and not time_iterator->is_finished())
              {
                std::ostringstream str;
                str << "maximum wall time of " << param.max_wall_time
                    << " s reached: the simulation stops at t = " << std::scientific
                    << std::setprecision(4) << time_iterator->get_current_time()
                    << " (continue with restart/load = 0)";
                Journal::print_line(scratch_data->get_pcout(0), str.str(), "restart");
                stop = true;
              }
          }

        if (profiling_monitor and profiling_monitor->now())
          profiling_monitor->print(scratch_data->get_pcout(1),
                                   scratch_data->get_timer(),
                                   scratch_data->get_mpi_comm());
      }

    if (profiling_monitor)
      profiling_monitor->print(scratch_data->get_pcout(1),
                               scratch_data->get_timer(),
                               scratch_data->get_mpi_comm());

    Journal::print_end(scratch_data->get_pcout(1));
  }

  template <int dim, typename number>
  void
  NarrowBandApplication<dim, number>::initialize()
  {
    scratch_data =
      std::make_shared<ScratchData<dim, dim, number>>(simulation_case->mpi_communicator,
                                                      param.base.verbosity_level,
                                                      true /*do_matrix_free*/);

    ScopedName                 sc("initialize");
    dealii::TimerOutput::Scope scope(scratch_data->get_timer(), sc);

    scratch_data->set_mapping(FiniteElementUtils::create_mapping<dim>(param.base.fe));

    time_iterator = std::make_unique<TimeIntegration::TimeIterator<number>>(param.time_stepping);

    // restart: mesh of the saved state (before the DoFHandlers are created)
    const bool do_load = param.restart.load >= 0;
    if (do_load)
      load_triangulation();

    // The narrow-band operation attaches its DoFHandlers and its quadrature rule to the scratch
    // data.
    narrow_band_operation = std::make_unique<NarrowBandLevelSetOperation<dim, number>>(
      *scratch_data,
      *simulation_case->triangulation,
      param.narrow_band,
      param.base.fe.degree,
      simulation_case->get_field_function("prescribed_velocity", "level_set"),
      &param.normal_vector,
      &param.curvature);

    post_processor = std::make_unique<Postprocessor<dim, number>>(scratch_data->get_mpi_comm(),
                                                                  param.output,
                                                                  param.time_stepping,
                                                                  scratch_data->get_mapping(),
                                                                  *simulation_case->triangulation,
                                                                  scratch_data->get_pcout(2));

    if (do_load)
      load_state();
    else
      {
        const auto &initial_condition = *simulation_case->get_initial_condition("level_set");
        narrow_band_operation->set_initial_condition(
          initial_condition,
          simulation_case->reinitialize_initial_condition(),
          simulation_case->get_cellwise_initial_condition());

        // output of the initial state
        output_results(0, param.time_stepping.start_time, false);
      }

    // restart: the intervals of the restart files start at the initial or the restored time
    if (param.restart.save >= 0 or do_load)
      restart_monitor =
        std::make_unique<Restart::RestartMonitor<number>>(param.restart, *time_iterator);

    if (param.profiling.verbosity != Profiling::ProfilingVerbosity::none)
      profiling_monitor =
        std::make_unique<Profiling::ProfilingMonitor<number>>(param.profiling, *time_iterator);
  }

  template <int dim, typename number>
  void
  NarrowBandApplication<dim, number>::save_restart()
  {
    ScopedName                 sc("save_restart");
    dealii::TimerOutput::Scope scope(scratch_data->get_timer(), sc);

    namespace fs            = std::filesystem;
    const MPI_Comm mpi_comm = scratch_data->get_mpi_comm();
    const bool     is_root  = dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0;

    // keep the previous states: the files i are copied to i + 1 (root process)
    restart_monitor->prepare_save();
    MPI_Barrier(mpi_comm);

    const std::string prefix = param.restart.prefix + "_0";

    // state, which is the same on all processes (written to a temporary file, which replaces
    // the file of the previous state once all files have been written)
    if (is_root)
      {
        std::ofstream file(prefix + "_problem.restart.tmp", std::ios::binary);
        AssertThrow(file,
                    dealii::ExcMessage("The restart file " + prefix +
                                       "_problem.restart.tmp could not be opened."));
        boost::archive::binary_oarchive archive(file);
        archive << static_cast<const TimeIntegration::TimeIterator<number> &>(*time_iterator);
        archive << static_cast<const Postprocessor<dim, number> &>(*post_processor);
        archive << static_cast<const NarrowBandLevelSetOperation<dim, number> &>(
          *narrow_band_operation);
      }

    // mesh and cell-wise state of the narrow band (all processes)
    narrow_band_operation->prepare_for_serialization();
    simulation_case->triangulation->save(prefix + "_tria");

    MPI_Barrier(mpi_comm);
    if (is_root)
      fs::rename(prefix + "_problem.restart.tmp", prefix + "_problem.restart");
    MPI_Barrier(mpi_comm);

    std::ostringstream str;
    str << "write restart files " << prefix << "_* (t = " << std::scientific << std::setprecision(4)
        << time_iterator->get_current_time() << ", time step "
        << time_iterator->get_current_time_step_number() << ")";
    Journal::print_line(scratch_data->get_pcout(0), str.str(), "restart");
  }

  template <int dim, typename number>
  void
  NarrowBandApplication<dim, number>::load_triangulation()
  {
    ScopedName                 sc("load_restart");
    dealii::TimerOutput::Scope scope(scratch_data->get_timer(), sc);

    namespace fs             = std::filesystem;
    const std::string prefix = param.restart.prefix + "_" + std::to_string(param.restart.load);
    AssertThrow(fs::exists(prefix + "_problem.restart") and fs::exists(prefix + "_tria"),
                dealii::ExcMessage("The restart files " + prefix + "_* do not exist."));

    // Triangulation::load() requires the coarse mesh: the refinement of the case is removed
    auto &triangulation = *simulation_case->triangulation;
    for (unsigned int n = 0; triangulation.n_global_levels() > 1; ++n)
      {
        AssertThrow(n < 64,
                    dealii::ExcMessage("The mesh of the case could not be coarsened to its "
                                       "coarse mesh before loading the restart files."));
        for (const auto &cell : triangulation.active_cell_iterators())
          if (cell->is_locally_owned() and cell->level() > 0)
            cell->set_coarsen_flag();
        triangulation.execute_coarsening_and_refinement();
      }

    triangulation.load(prefix + "_tria");

    Journal::print_line(scratch_data->get_pcout(0),
                        "load restart files " + prefix + "_*",
                        "restart");
  }

  template <int dim, typename number>
  void
  NarrowBandApplication<dim, number>::load_state()
  {
    ScopedName                 sc("load_restart");
    dealii::TimerOutput::Scope scope(scratch_data->get_timer(), sc);

    const std::string prefix = param.restart.prefix + "_" + std::to_string(param.restart.load);

    // state, which is the same on all processes (read by all processes)
    {
      std::ifstream file(prefix + "_problem.restart", std::ios::binary);
      AssertThrow(file,
                  dealii::ExcMessage("The restart file " + prefix +
                                     "_problem.restart could not be opened."));
      boost::archive::binary_iarchive archive(file);
      archive >> *time_iterator;
      archive >> *post_processor;
      archive >> *narrow_band_operation;
    }

    // cell-wise state of the narrow band
    narrow_band_operation->deserialize();

    std::ostringstream str;
    str << "restart at t = " << std::scientific << std::setprecision(4)
        << time_iterator->get_current_time() << " (time step "
        << time_iterator->get_current_time_step_number() << ")";
    Journal::print_line(scratch_data->get_pcout(0), str.str(), "restart");
  }

  template <int dim, typename number>
  double
  NarrowBandApplication<dim, number>::elapsed_wall_time() const
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_time_start)
      .count();
  }

  template <int dim, typename number>
  void
  NarrowBandApplication<dim, number>::output_results(const unsigned int time_step,
                                                     const number       time,
                                                     const bool         force_output)
  {
    if (not post_processor->is_output_timestep(time_step, time) and not force_output)
      return;

    GenericDataOut<dim, number> generic_data_out(scratch_data->get_mapping(),
                                                 time,
                                                 param.output.output_variables);
    narrow_band_operation->attach_output_vectors(generic_data_out);

    if (param.output.do_user_defined_postprocessing)
      simulation_case->do_postprocessing(generic_data_out);

    // The postprocessor checks the output interval again; thus, the forced output (after the last
    // time step) has to be passed on. The paraview files are only written if enabled.
    post_processor->process(time_step, generic_data_out, time, force_output);
  }

  template class NarrowBandApplication<1, double>;
  template class NarrowBandApplication<2, double>;
  template class NarrowBandApplication<3, double>;
} // namespace MeltPoolDG::LevelSet

int
main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  MPI_Comm mpi_comm(MPI_COMM_WORLD);
  MeltPoolDG::default_main<MeltPoolDG::LevelSet::NarrowBandCaseParameters<double>,
                           MeltPoolDG::LevelSet::NarrowBandCase,
                           MeltPoolDG::LevelSet::NarrowBandApplication>(argc, argv, mpi_comm);
  return 0;
}

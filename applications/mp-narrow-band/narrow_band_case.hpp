#pragma once

#include <deal.II/base/exceptions.h>
#include <deal.II/base/parameter_handler.h>

#include <meltpooldg/core/base_data.hpp>
#include <meltpooldg/core/parameters_base.hpp>
#include <meltpooldg/core/simulation_case_base.hpp>
#include <meltpooldg/level_set/curvature_data.hpp>
#include <meltpooldg/level_set/narrow_band_data.hpp>
#include <meltpooldg/level_set/narrow_band_level_set_operation.hpp>
#include <meltpooldg/level_set/normal_vector_data.hpp>
#include <meltpooldg/post_processing/output_data.hpp>
#include <meltpooldg/time_integration/time_stepping_data.hpp>
#include <meltpooldg/utilities/profiling_data.hpp>
#include <meltpooldg/utilities/restart_data.hpp>

#include <limits>
#include <string>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Parameters of the semi-Lagrangian narrow-band level-set application.
   */
  template <typename number>
  struct NarrowBandCaseParameters : public ParametersBase
  {
    NarrowBandCaseParameters()
    {
      // Defaults of the normal vector and the curvature of the continuous level set on the cut
      // cells (narrow band/continuous level set): no damping. The cut cells form a band of one to
      // two cells with a natural boundary at the cell faces; the damping eta = c h^2 acts across
      // the whole band and biases the normal vector and the curvature independently of h (see
      // NarrowBandContinuousLevelSet).
      normal_vector.filter_parameter = 0.;
      curvature.filter_parameter     = 0.;
    }

  protected:
    void
    add_parameters(dealii::ParameterHandler &prm) final
    {
      base.add_parameters(prm);
      time_stepping.add_parameters(prm);
      narrow_band.add_parameters(prm);
      normal_vector.add_parameters(prm);
      curvature.add_parameters(prm);
      output.add_parameters(prm);
      profiling.add_parameters(prm);
      restart.add_parameters(prm);

      prm.enter_subsection("restart");
      {
        prm.add_parameter(
          "max wall time",
          max_wall_time,
          "Maximum wall-clock time in seconds (zero: no limit). After the first time step, at "
          "whose end the elapsed wall-clock time exceeds this value, the restart files are "
          "written and the simulation stops, such that it can be continued with 'load' = 0. "
          "Set it to the time limit of the job minus a margin for the last time step and for "
          "writing the restart files. Requires 'save' >= 0.",
          dealii::Patterns::Double(0.));
      }
      prm.leave_subsection();
    }

    void
    post(const std::string &parameter_filename) final
    {
      normal_vector.post(base.verbosity_level);
      curvature.post(base.verbosity_level);
      output.post(time_stepping.time_step_size, parameter_filename);
      restart.post(output.directory);

      // check input parameters for validity
      AssertThrow(base.fe.type == FiniteElementType::FE_DGQ,
                  dealii::ExcMessage("The narrow-band level set requires FE_DGQ elements."));
      narrow_band.check_input_parameters(base.fe.degree);
      profiling.check_input_parameters(time_stepping.time_step_size);
      restart.check_input_parameters(time_stepping.time_step_size);
      AssertThrow(max_wall_time <= 0. or restart.save >= 0,
                  dealii::ExcMessage("The parameter 'restart/max wall time' requires "
                                     "'restart/save' >= 0."));
    }

  public:
    BaseData                                  base;
    TimeIntegration::TimeSteppingData<number> time_stepping;
    NarrowBandData<number>                    narrow_band;
    /// Normal vector and curvature of the continuous level set on the cut cells (only the filter
    /// parameters, the linear solvers, the verbosity levels and 'curvature/enable' are used).
    NormalVectorData<number>         normal_vector;
    CurvatureData<number>            curvature;
    OutputData<number>               output;
    Profiling::ProfilingData<number> profiling;
    /// Restart (subsection restart): 'save' >= 0 writes restart files (the number of kept sets of
    /// files) every 'write time step size' (wall-clock seconds or simulation time, see 'time
    /// type'; default: every hour) and after the last time step; 'load' >= 0 continues the
    /// simulation from the restart files with this number (0: the latest).
    Restart::RestartData<number> restart;
    /// Maximum wall-clock time in seconds, after which the restart files are written and the
    /// simulation stops (zero: no limit).
    number max_wall_time = 0.;
  };

  /**
   * @brief Base class of the simulation cases of the semi-Lagrangian narrow-band level-set
   * application.
   *
   * A case has to provide the initial level-set field ("initial_condition", "level_set") and the
   * advection velocity ("prescribed_velocity", "level_set") as field functions.
   */
  template <int dim, typename number>
  class NarrowBandCase : public SimulationCaseBase<dim, number>
  {
  public:
    NarrowBandCaseParameters<number> parameters;

    NarrowBandCase(const std::string &parameter_file_in, MPI_Comm mpi_communicator_in)
      : SimulationCaseBase<dim, number>(parameter_file_in, mpi_communicator_in)
    {
      dealii::ParameterHandler prm;
      parameters.process_parameters_file(prm, parameter_file_in);
    }

    /**
     * @brief Optional initial level-set function, which is evaluated with the cell and is
     * interpolated onto the cut cells instead of the initial condition "level_set" (see
     * NarrowBandLevelSetOperation::set_initial_condition()). By default, it is empty.
     */
    virtual typename NarrowBandLevelSetOperation<dim, number>::CellwiseFunction
    get_cellwise_initial_condition() const
    {
      return {};
    }

    /**
     * @brief Return true, if the initial level set is redistanced when it is set (see
     * NarrowBandLevelSetOperation::set_initial_condition()). By default, it is not redistanced.
     */
    virtual bool
    reinitialize_initial_condition() const
    {
      return false;
    }
  };
} // namespace MeltPoolDG::LevelSet

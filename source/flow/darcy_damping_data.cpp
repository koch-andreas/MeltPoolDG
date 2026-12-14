#include <deal.II/base/patterns.h>

#include <meltpooldg/flow/darcy_damping_data.hpp>

namespace MeltPoolDG::Flow
{
  template <typename number>
  void
  DarcyDampingData<number>::add_parameters(dealii::ParameterHandler &prm)
  {
    prm.enter_subsection("darcy damping");
    {
      prm.add_parameter("mushy zone morphology",
                        mushy_zone_morphology,
                        "Mushy zone morphology for Darcy damping");
      prm.add_parameter("avoid div zero constant",
                        avoid_div_zero_constant,
                        "This parameter exists to avoid division by zero in the "
                        "Kozeny–Carman equation for the Darcy damping force.",
                        dealii::Patterns::Double(0.0, 1.0));
      prm.add_parameter("formulation",
                        formulation,
                        "Set the formulation of the Darcy damping force. Incompressible flow: "
                        "implicit = term in the Navier-Stokes system, explicit = source term. "
                        "Compressible multiphase flow (explicit time integration): "
                        "implicit = source term K u with K limited to K >= -rho / dt (unchanged "
                        "where dt |K| / rho <= 1, stable and monotone for any K); explicit = "
                        "source term K u, stable only for dt |K| / rho < 2.");
    }
    prm.leave_subsection();
  }

  template struct DarcyDampingData<double>;
} // namespace MeltPoolDG::Flow

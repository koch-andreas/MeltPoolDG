#include <meltpooldg/level_set/interface_points_data.hpp>

namespace MeltPoolDG::LevelSet
{
  void
  InterfacePointsData::add_parameters(dealii::ParameterHandler &prm)
  {
    prm.enter_subsection("interface points");
    {
      prm.add_parameter("enable",
                        enable,
                        "Set to true to seed Lagrangian points on the zero level-set of the "
                        "initial level-set and to advect them with the flow.");
      prm.add_parameter("n points 1d",
                        n_points_1d,
                        "Number of Gauss points per direction of the surface quadrature of the "
                        "zero level-set in each cut cell, at which the interface points are "
                        "seeded. By default (-1), the degree of the level-set plus one.",
                        dealii::Patterns::Integer(-1));
    }
    prm.leave_subsection();
  }

  void
  InterfacePointsData::post(const FiniteElementData &level_set_fe_data)
  {
    if (n_points_1d == -1)
      n_points_1d = level_set_fe_data.degree + 1;
  }

  void
  InterfacePointsData::check_input_parameters() const
  {
    AssertThrow(
      n_points_1d >= 1,
      dealii::ExcMessage(
        "The number of points per direction of the interface points must be at least one."));
  }
} // namespace MeltPoolDG::LevelSet

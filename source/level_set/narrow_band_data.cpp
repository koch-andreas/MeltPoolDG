#include <deal.II/base/exceptions.h>

#include <meltpooldg/level_set/narrow_band_data.hpp>

namespace MeltPoolDG::LevelSet
{
  template <typename number>
  void
  NarrowBandData<number>::add_parameters(dealii::ParameterHandler &prm)
  {
    prm.enter_subsection("narrow band");
    {
      prm.add_parameter(
        "level set update cfl",
        level_set_update_cfl,
        "Sub-cycling of the level-set update for small time steps. If positive, the level set of "
        "a time step is evaluated from the last reference level set at the foot points of the "
        "nodes at the time of the reference, i.e., without accumulating the interpolation errors "
        "of the intermediate time steps. The foot points are given by the characteristic map: the "
        "displacement D(x) = x - X(t_ref; x, t) of the nodes since the reference is stored as a "
        "continuous (FE_Q) field on the candidate cells of the reference and composed in each "
        "time step with the backward characteristic of the time step, D^{n+1}(x) = x - y + D^n(y) "
        "with y = X(t^n; x, t^{n+1}) (one fourth-order Runge-Kutta step), which only requires the "
        "velocity of the current time step. The geometric redistancing, the insertion of new "
        "interface points and the update of the reference are performed, once the maximum "
        "displacement of the nodes since the reference exceeds this value times the cell size. "
        "Thus, the number of these operations, whose errors accumulate, does not grow with the "
        "number of time steps. Recommended: 0.5 (at most 0.9, since the interface must not leave "
        "the candidate cells of the reference). Zero: update in every time step.",
        dealii::Patterns::Double(0.0, 0.9));

      prm.enter_subsection("advected points");
      {
        prm.add_parameter(
          "unresolved distance",
          advected_points.unresolved_distance,
          "Distance relative to the cell size, below which advected interface points of opposite "
          "orientation are not used in the redistancing (unresolved interface, e.g., both sides "
          "of a thin filament); the level set of the cut cells closer than 'subcell buffer' times "
          "the cell size to them is given by the L2-projection of the signed distance to the "
          "points (subcell distance).",
          dealii::Patterns::Double(0.0));
        prm.add_parameter(
          "support tolerance",
          advected_points.support_tolerance,
          "Advected interface points, at which the magnitude of the advected level set exceeds "
          "this value times the cell size, are removed (parts of the interface, which the level "
          "set has lost).",
          dealii::Patterns::Double(0.0));
        prm.add_parameter(
          "merge distance",
          advected_points.merge_distance,
          "Merge distance c_m relative to the cell size of the merge and break-up rules for "
          "topology changes. Merge rule (e.g., merging droplets): with the approach a = dt max(0, "
          "(u(x - h n) - u(x)) . n) of the flow on the outer side of an advected interface point "
          "within one time step, a point in a converging flow (the positive part of the normal "
          "velocity difference (u(x - h n) - u(x)) . n exceeds a quarter of the magnitude |u(x - h "
          "n) - u(x)| of the velocity difference, independent of a superposed uniform translation) "
          "is removed, if the advected level set at the distance c_m h + a on the outer side of "
          "the point (opposite to its normal vector) exceeds the value at the point (the point "
          "lies inside of the phase or at a gap thinner than about c_m h + a), or if a point of a "
          "different orientation (n_i . n_j < 1/2) is closer than the sum of the approaches of the "
          "two points and each of them lies on the outer side of the other one (the gap has closed "
          "within the time step). Break-up rule (e.g., a neck, which pinches off): the same on the "
          "inner side of the point (in the direction of its normal vector; the point is removed, "
          "if the level set on the inner side is smaller than the value at the point, or if a "
          "point of a different orientation within the sum of the approaches lies on the inner "
          "side, face to face). The points move forward in time and cannot represent the "
          "disappearance of colliding parts of the interface, while the advected level set "
          "(backward characteristics) already contains the merged or broken-up interface. Wider "
          "gaps, thicker parts of the phase and thin filaments in shear or rotating flows are "
          "kept. Zero disables both rules.",
          dealii::Patterns::Double(0.0));
        prm.add_parameter("patch radius",
                          advected_points.patch_radius,
                          "Radius of the patches of the subcell distance relative to h / (p + 1). "
                          "The usable points of a cut cell share the measure of the zero level set "
                          "of the advected level set in the cell equally (weights of the penalty "
                          "term of the redistancing).",
                          dealii::Patterns::Double(0.0));
        prm.add_parameter("subcell buffer",
                          advected_points.subcell_buffer,
                          "Distance relative to the cell size, within which the cut cells around "
                          "unresolved points are treated as unresolved cells.",
                          dealii::Patterns::Double(0.0));
        prm.add_parameter("subcell subdivisions",
                          advected_points.subcell_subdivisions,
                          "Number of subdivisions per direction of the iterated Gauss quadrature "
                          "of the L2-projection of the subcell distance and of the sign check.",
                          dealii::Patterns::Integer(1));
        prm.add_parameter(
          "gap interpolation distance",
          advected_points.gap_interpolation_distance,
          "Gap filling by interpolation (2D and 3D): gaps between two neighboring points (mutual "
          "nearest points of the same orientation, see 'gap interpolation max angle', within 60 "
          "degrees of the tangent plane in angular sectors of the tangent plane: 2 in 2D, 8 in "
          "3D), which are closer than this value times the cell size, are filled by the cubic "
          "Hermite interpolation between the points (positions and normal vectors); an "
          "interpolated point is only inserted, if it is supported by the level set (|phi| <= "
          "'support tolerance' h, phi increasing along the normal vector). The remaining parts of "
          "the interface without points are represented by the level set (penalty at the Gauss "
          "points of its zero level set). Zero: no interpolation.",
          dealii::Patterns::Double(0.0));
        prm.add_parameter(
          "gap interpolation max angle",
          advected_points.gap_interpolation_max_angle,
          "Maximum angle (in degrees, between 0 and 90) between the normal vectors of the two "
          "neighboring points of a gap filled by interpolation (see 'gap interpolation "
          "distance').",
          dealii::Patterns::Double(0.0, 90.0));
      }
      prm.leave_subsection();

      prm.enter_subsection("continuous reinitialization");
      {
        prm.add_parameter(
          "penalty",
          continuous_reinitialization.penalty,
          "Geometric redistancing at each update of the reference: one L2-projection of the signed "
          "distance onto the continuous space of the cut cells and the level set layer with the "
          "interface penalty at the points. The distance is the distance to the zero level set of "
          "the evaluated level set (closest-point search on the polynomials of the cut cells) with "
          "the sign of the evaluated level set, in the unresolved cells the subcell distance to "
          "the points; nodes of cells, in which the projection changes the sign of the evaluated "
          "level set away from the interface, are blended towards the evaluated level set. This "
          "parameter is the dimensionless penalty gamma of the interface term gamma h sum_q w_q "
          "phi(x_q)^2 at the points (h: cell size, w_q: weights of the points in real space) "
          "relative to the L2 term.",
          dealii::Patterns::Double(0.0));
        prm.add_parameter("sign margin",
                          continuous_reinitialization.sign_margin,
                          "Geometric redistancing: the sign of the projected level set is "
                          "checked against the evaluated level set at the Gauss-Lobatto points "
                          "(p + 3 per direction) of each cut cell, at which the magnitude of the "
                          "evaluated level set exceeds this value times the cell size.",
                          dealii::Patterns::Double(0.0));
      }
      prm.leave_subsection();

      prm.enter_subsection("continuous level set");
      {
        prm.add_parameter(
          "enable",
          continuous_level_set.enable,
          "Compute the continuous level-set field on the cut cells (FE_Q of the same degree, "
          "interpolation of the level set) after each time step and the normal vector "
          "(projection of its gradient, normalized at the nodes) and the curvature (projection of "
          "-div n) with the filter parameters and linear solvers of the subsections 'normal "
          "vector' and 'curvature'. A filter parameter of zero is recommended: the damping biases "
          "the normal vector and the curvature on the thin band of cut cells independently of the "
          "mesh size. The fields are written to the output as level_set_cg, normal and "
          "curvature.");
      }
      prm.leave_subsection();
    }
    prm.leave_subsection();
  }

  template <typename number>
  void
  NarrowBandData<number>::check_input_parameters(const unsigned int fe_degree) const
  {
    AssertThrow(fe_degree >= 1, dealii::ExcMessage("The narrow-band level set requires p >= 1."));
  }

  template struct NarrowBandData<double>;
} // namespace MeltPoolDG::LevelSet

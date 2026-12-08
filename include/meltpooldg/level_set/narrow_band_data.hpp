#pragma once

#include <deal.II/base/parameter_handler.h>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Parameters of the semi-Lagrangian narrow-band level set (see
   * NarrowBandLevelSetOperation).
   *
   * The level set is stored on the cut cells and one layer of their vertex neighbors. In each
   * time step, it is evaluated by the semi-Lagrangian advection on these cells and their vertex
   * neighbors (candidate cells), from which the new cut cells are determined. At each update of
   * the reference (see level_set_update_cfl), the level set is redistanced geometrically with the
   * penalty at the advected interface points (see NarrowBandContinuousReinitialization and
   * NarrowBandInterfacePoints).
   */
  template <typename number = double>
  struct NarrowBandData
  {
    /// Sub-cycling of the level-set update. If positive, the level set of a time step is
    /// evaluated from the last reference level set at the foot points of the nodes at the time of
    /// the reference (characteristic map, see NarrowBandCharacteristicMap), and the geometric
    /// redistancing, the insertion of new interface points and the update of the reference are
    /// only performed, once the maximum displacement of the nodes since the reference exceeds this
    /// value times the cell size. Thus, the number of these operations per unit time does not
    /// depend on the time-step size. Zero: update in every time step.
    number level_set_update_cfl = 0.;

    /// Parameters of the advected interface points (see NarrowBandInterfacePoints).
    struct AdvectedPoints
    {
      /// Distance relative to the cell size, below which points of opposite orientation are not
      /// used (unresolved interface, e.g., both sides of a thin filament). In the cells around
      /// them, the level set is given by the subcell distance to the points.
      number unresolved_distance = 2.0;

      /// Points, at which the magnitude of the advected level set exceeds this value times the
      /// cell size, are removed (parts of the interface, which the level set has lost).
      number support_tolerance = 0.2;

      /// Merge distance c_m relative to the cell size of the merge and break-up rules for
      /// topology changes (e.g., merging droplets, a neck, which pinches off): points of two parts
      /// of the interface, which have collided within the time step or whose gap (merge rule) or
      /// part of the phase (break-up rule) between them is thinner than about c_m h, are removed
      /// (zero: no rules, see NarrowBandInterfacePoints).
      number merge_distance = 0.05;

      /// Radius of the patches of the subcell distance relative to h / (p + 1).
      number patch_radius = 0.75;

      /// Subcell distance: distance relative to the cell size, within which the cells around
      /// unresolved points are projected (buffer).
      number subcell_buffer = 1.0;

      /// Subcell distance: number of subdivisions per direction of the iterated Gauss quadrature
      /// of the L2-projection.
      unsigned int subcell_subdivisions = 4;

      /// Gap filling by interpolation: gaps between two neighboring points (mutual nearest points
      /// of the same orientation in angular sectors of their tangent planes), which are closer
      /// than this value times the cell size, are filled by the cubic Hermite interpolation
      /// between the points (positions and normal vectors); the remaining parts of the interface
      /// without points are represented by the zero level set (zero: no interpolation). The ghost
      /// distance of the points is at least this value plus one cell.
      number gap_interpolation_distance = 3.;

      /// Maximum angle (in degrees, between 0 and 90) between the normal vectors of the two
      /// neighboring points of a gap filled by interpolation.
      number gap_interpolation_max_angle = 75.;

      /**
       * @brief Number of Gauss points per direction of the surface quadrature, at which the
       * points are seeded on the initial zero level set, for the polynomial degree @p fe_degree
       * of the level set (p + 1).
       */
      static unsigned int
      get_points_per_direction(const unsigned int fe_degree)
      {
        return fe_degree + 1;
      }
    } advected_points;

    /// Geometric redistancing of the level set at each update of the reference (see
    /// NarrowBandContinuousReinitialization::redistance_geometric()).
    struct ContinuousReinitialization
    {
      /// Dimensionless penalty gamma of the interface term gamma h sum_q w_q phi(x_q)^2 at the
      /// points relative to the L2 term.
      number penalty = 100.;

      /// The sign of the redistanced level set is checked against the evaluated level set at the
      /// points, at which the magnitude of the evaluated level set exceeds this value times the
      /// cell size.
      number sign_margin = 0.1;
    } continuous_reinitialization;

    /// Continuous level-set field on the cut cells (interpolation of the level set) and the normal
    /// vector and the curvature computed from it (see NarrowBandContinuousLevelSet).
    struct ContinuousLevelSet
    {
      /// Compute the continuous level set, the normal vector and the curvature.
      bool enable = false;
    } continuous_level_set;

    /**
     * @brief Add the parameters to the parameter handler.
     *
     * @param prm The parameter handler to which the parameters are added.
     */
    void
    add_parameters(dealii::ParameterHandler &prm);

    /**
     * @brief Check the parameters for validity.
     *
     * @param fe_degree Polynomial degree of the level-set field.
     */
    void
    check_input_parameters(const unsigned int fe_degree) const;
  };
} // namespace MeltPoolDG::LevelSet

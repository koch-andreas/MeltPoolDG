#pragma once

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>

#include <deal.II/grid/cell_id.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/non_matching/immersed_surface_quadrature.h>

#include <meltpooldg/level_set/narrow_band_data.hpp>

#include <boost/serialization/vector.hpp>

#include <array>
#include <functional>
#include <map>
#include <optional>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Points of the interface, which are advected with the velocity (front tracking), for the
   * interface penalty term of the reinitialization of the narrow-band level set.
   *
   * The points are seeded at the quadrature points of the zero level set $\Gamma_h$ of the
   * initial level set on the cut cells (seed()), with the normal vectors of the surface quadrature
   * in real space. A point carries only its position and its normal vector. Each time step, they
   * are moved along the characteristics
   * $\mathrm{d}\boldsymbol{x} / \mathrm{d}t = \boldsymbol{u}(\boldsymbol{x}, t)$ from $t^n$ to
   * $t^{n+1}$ by the classical fourth-order Runge-Kutta method (advect()), i.e., independently of
   * the interpolation of the advected level set. After the advection, every point is assigned to
   * the cell of the band that contains it (locate()), and the point set is repaired locally:
   * - points outside of the band are removed,
   * - points, which are not supported by the advected level set $\tilde\phi$, are removed:
   *   $|\tilde\phi(\boldsymbol{x})| > c_s h$ (support tolerance $c_s$, default 0.2) or
   *   $\boldsymbol{n} \cdot \nabla \tilde\phi(\boldsymbol{x}) \leq 0$ (e.g., parts of the
   *   interface, which are not resolved by the level set and have been lost by it, such as the
   *   tip of a thin filament); thus, the points do not reintroduce parts of the interface, which
   *   the level set does not contain,
   * - after the update of the level set (at the end of the time step, i.e., after the
   *   reinitialization and the closed-interface correction), the quadrature points of its zero
   *   level set, whose distance to all points exceeds $h / n$ ($n$ points per direction of the
   *   surface quadrature), are added as new points (insert_points(); gaps of the point set due to
   *   the stretching of the interface or after the removal of points); in 2D, the gaps between two
   *   neighboring points along the interface are first filled by the cubic Hermite interpolation
   *   between the points, in 3D by the interpolation across the gap between the neighboring points
   *   (pack_interpolated_gap_points()), and with the trusted insertion, the
   *   remaining gaps are only filled from the parts of the zero level set, which are supported by
   *   points (a new point is never more accurate than its source, and the flow can amplify its
   *   error),
   * - minimum spacing (compression of the interface): a point is removed if an older point with
   *   the same orientation ($\boldsymbol{n}_i \cdot \boldsymbol{n}_j > 0$, smaller index), which is
   *   kept, is closer than $h / (3 n)$; this is the counterpart of the insertion at gaps larger
   *   than $h / n$, i.e., the spacing of the points stays between $h / (3n)$ and $h / n$,
   * - merge rule (topology change, merge distance $c_m > 0$): the points of two parts of the
   *   interface, which have collided, are removed. The points move forward in time and cannot
   *   represent the disappearance of the parts of the interface, which collide (e.g., the facing
   *   sides of two merging droplets, whose points stop at the plane of the collision inside of
   *   the merged phase), while the advected level set, which is evaluated along the backward
   *   characteristics, already contains the merged interface. With the approach
   *   $a = \Delta t \max(0, (\boldsymbol{u}(\boldsymbol{x} - h \boldsymbol{n}) -
   *   \boldsymbol{u}(\boldsymbol{x})) \cdot \boldsymbol{n})$ of the flow on the outer side
   *   of a point within one time step (nonzero for converging flows, zero for rigid-body
   *   motions), a supported point in a converging flow (the positive part of the normal velocity
   *   difference $(\boldsymbol{u}(\boldsymbol{x} - h \boldsymbol{n}) -
   *   \boldsymbol{u}(\boldsymbol{x})) \cdot \boldsymbol{n}$ exceeds a quarter of the magnitude
   *   $|\boldsymbol{u}(\boldsymbol{x} - h \boldsymbol{n}) - \boldsymbol{u}(\boldsymbol{x})|$
   *   of the velocity difference, i.e., the flow on the outer side approaches the point within
   *   an angle of about 75 degrees to the normal, independent of a superposed uniform
   *   translation, e.g., two parts of the interface pushed against each other; not the points of
   *   thin gaps or filaments in shear or rotating flows, which the level set does not resolve) is
   *   removed, (a) if the advected level set at the probe
   *   $\boldsymbol{x} - \delta \boldsymbol{n}$, $\delta = c_m h + a$, on its outer side
   *   exceeds the value at the point by more than $\delta / 4$ (for a point on the interface,
   *   it decreases by about $\delta$), i.e., the point lies inside of the phase or at a gap
   *   thinner than about $\delta$, or (b) if a point of a different orientation
   *   ($\boldsymbol{n}_i \cdot \boldsymbol{n}_j < 1/2$) is closer than the sum of the
   *   approaches of the two points and each of them lies on the outer side of the other one
   *   (back to back, i.e., the gap between the two parts has closed within the time step). Thin
   *   filaments (both sides face each other) and gaps wider than $\delta$ are kept. After the
   *   removal, the advected level set determines the interface in these cells, and new points
   *   are inserted from the merged interface,
   * - break-up rule (topology change, also for $c_m > 0$): the same on the inner side of the
   *   points, where the phase between two parts of the interface vanishes (e.g., a neck, which
   *   pinches off): with the approach $a = \Delta t \max(0, (\boldsymbol{u}(\boldsymbol{x}) -
   *   \boldsymbol{u}(\boldsymbol{x} + h \boldsymbol{n})) \cdot \boldsymbol{n})$ of the flow on
   *   the inner side, a supported point in a flow converging on its inner side is removed,
   *   (a) if the advected level set at the probe $\boldsymbol{x} + \delta \boldsymbol{n}$ is
   *   smaller than the value at the point by more than $\delta / 4$ (for a point on the
   *   interface, it increases by about $\delta$), i.e., the point lies in the other phase or at
   *   a part of the phase thinner than about $\delta$, or (b) if a point of a
   *   different orientation is closer than the sum of the approaches and each of them lies on
   *   the inner side of the other one (face to face, i.e., the part of the phase between them
   *   has vanished within the time step). In addition, a point is removed, if it has crossed a
   *   line of converging characteristics within the time step, i.e., if the velocity changes
   *   along its path by $\Delta = \boldsymbol{u}(\boldsymbol{x}^n, t^n) -
   *   \boldsymbol{u}(\boldsymbol{x}^{n+1}, t^{n+1})$, and the velocity at
   *   $\boldsymbol{x}^{n+1} - \Delta t\, \Delta$ differs from the velocity at the new position
   *   by more than $|\Delta| / 2$ (the point has passed a jump of the velocity, which pushes it
   *   back; impossible for a Lipschitz-continuous velocity with
   *   $\Delta t |\nabla \boldsymbol{u}| < 1/2$; independent of a superposed uniform
   *   translation), e.g., the points of the two sides of a tip, which are squeezed together
   *   tangentially.
   * The reinitialization then enforces $\phi_h = 0$ weakly at the points
   * (get_surface_quadrature()) instead of at the zero level set of the advected level set in the
   * cut cells containing usable points (see below). The cut cells are still determined from the
   * advected level set, and points in cells, which are not cut, are not used: the points only
   * correct the position of the zero level set, but never create new parts of it. Since the
   * points are not reseeded from the reinitialized level set, the fitting errors of the
   * reinitialization do not accumulate in the positions of the points.
   *
   * The normal vectors of the points are advected together with the points (Nanson's formula for
   * the area-weighted normal vector $\boldsymbol{m}$ of a material surface element:
   * $\mathrm{d}\boldsymbol{m} / \mathrm{d}t = (\nabla \cdot \boldsymbol{u}) \boldsymbol{m} -
   * (\nabla \boldsymbol{u})^T \boldsymbol{m}$, starting from $\boldsymbol{m} = \boldsymbol{n}$
   * at $t^n$, $\boldsymbol{n} = \boldsymbol{m} / |\boldsymbol{m}|$, where the velocity gradient
   * is approximated by central differences). The usable points of a cut cell share the measure of
   * the zero level set of the advected level set in the cell equally (weights of the penalty
   * term, get_surface_quadrature()). A point is not used in the surface quadrature, if a point of
   * opposite orientation
   * ($\boldsymbol{n}_i \cdot \boldsymbol{n}_j < 0$) is closer than $c_u h$ (unresolved distance
   * $c_u$, default 2), since the interface is not resolved there (e.g., both sides of a thin
   * filament or a sharp tip). In cut cells without usable points, the reinitialization uses the
   * zero level set of the advected level set as before. The points are kept and used again, once
   * they are separated by the flow. The level set of the cut cells around unresolved points is
   * given by the L2-projection of the signed distance to all points evaluated at the subcell scale
   * (for_each_unresolved_cell()), i.e., by an exact redistancing, which resolves the medial axis
   * of a thin filament, and its best approximation by the polynomials of the cells, which is
   * prescribed in the reinitialization of the other cut cells.
   *
   * Parallel storage: a point is owned by the process, which owns the cell of the band containing
   * it (on the common boundary of several cells: the cell with the smallest CellId), and only the
   * owner advects it and decides about it. After the advection, the points are handed over to the
   * processes owning their new cells (locate()). In addition, every process stores read-only
   * copies of the points of the other processes within the ghost distance $c_g h$ of its cells of
   * the band (ghost points; $c_g$ at least the unresolved distance plus the buffer of the subcell
   * distance), i.e., all neighbors of its points within the distances of the rules (unresolved
   * distance, minimum spacing, gap insertion, pair test, nearest points of the subcell distance).
   * Every point has a unique id (generation, i.e., number of the seeding or insertion, rank of
   * the creating process, index), whose order is the age of the points (minimum spacing: the
   * older point is kept); the owned points are sorted by their ids. The decisions are thus
   * independent of the distribution of the points: the results equal those of a single process
   * with the same order of creation.
   *
   * @note Requires parallelepiped cells and a triangulation without hanging nodes (as the
   * semi-Lagrangian advection).
   */
  template <int dim, typename number>
  class NarrowBandInterfacePoints
  {
  public:
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    /**
     * @brief Statistics of the assignment of the points to the cells (summed over all processes).
     */
    struct Statistics
    {
      /// Number of points (after the repair of the point set).
      unsigned int n_points = 0;

      /// Number of points, which are not located in a cell of the band (removed).
      unsigned int n_points_outside = 0;

      /// Number of points, which are not supported by the advected level set (removed).
      unsigned int n_unsupported_points = 0;

      /// Number of points removed by the merge rule (collision of two parts of the interface).
      unsigned int n_collided_points = 0;

      /// Number of new points seeded in the gaps of the point set.
      unsigned int n_inserted_points = 0;

      /// Number of points removed, since an older point with the same orientation is closer
      /// than the minimum spacing h / (3 n).
      unsigned int n_spacing_removed_points = 0;

      /// Number of usable points in cells, which are not cut by the zero level set of the
      /// advected level set (not used).
      unsigned int n_points_in_non_cut_cells = 0;

      /// Number of cut cells without usable points (zero level set used).
      unsigned int n_cut_cells_without_points = 0;

      /// Number of points with a point of opposite orientation (n_i . n_j < 0) closer than the
      /// unresolved distance, which are not used in the surface quadrature.
      unsigned int n_unresolved_points = 0;

      /// Number of gap points, which are not inserted, since their cell is excluded (see
      /// insert_points()).
      unsigned int n_untrusted_gap_points = 0;

      /// Gap filling by interpolation: number of interpolated points and number of interpolated
      /// points rejected by the support check.
      unsigned int n_interpolated_points          = 0;
      unsigned int n_rejected_interpolated_points = 0;

      /// Gap filling by the interpolation across the gap: number of gap points (quadrature points
      /// of the zero level set farther than h / n from all points), which are not interpolated
      /// (not enclosed by neighboring points or inconsistent curves).
      unsigned int n_open_gap_points = 0;
    };

    /**
     * @brief Constructor.
     *
     * @param pcout Output stream for the statistics.
     * @param unresolved_distance Distance relative to the cell size, below which points of
     * opposite orientation are not used (unresolved interface).
     * @param support_tolerance Maximum magnitude of the advected level set at a supported point
     * relative to the cell size.
     * @param merge_distance Merge distance $c_m$ relative to the cell size of the merge rule
     * (zero: no merge rule), see the class documentation.
     * @param patch_radius Radius of the patches of the subcell distance relative to $h / n$ (see
     * for_each_unresolved_cell()).
     * @param ghost_distance Distance $c_g$ relative to the (maximum) cell size of the band, within
     * which the points of the other processes are stored as ghost points (at least the unresolved
     * distance plus the buffer of the subcell distance).
     */
    explicit NarrowBandInterfacePoints(const dealii::ConditionalOStream &pcout,
                                       const double                      unresolved_distance = 2.0,
                                       const double                      support_tolerance   = 0.2,
                                       const double                      merge_distance      = 0.,
                                       const double                      patch_radius        = 0.75,
                                       const double                      ghost_distance      = 4.0);

    /**
     * @brief Seed the points on the zero level set of a level set (all previous points are
     * removed).
     *
     * @param dof_handler DoFHandler of the level set (FE_DGQ on the cells with DoFs).
     * @param level_set Level set.
     * @param n_points_1d Number of Gauss points per direction of the surface quadrature.
     */
    void
    seed(const dealii::DoFHandler<dim> &dof_handler,
         const VectorType              &level_set,
         const unsigned int             n_points_1d);

    /**
     * @brief Move the points along the characteristics from $t^n$ to $t^{n+1} = t^n + \Delta t$
     * (classical fourth-order Runge-Kutta method).
     *
     * @param velocity Advection velocity (dim components). Its time is restored on exit.
     * @param time Time $t^n$.
     * @param time_step Time-step size $\Delta t$.
     */
    void
    advect(dealii::Function<dim> &velocity, const number time, const number time_step);

    /**
     * @brief Assign the points to the cells of the band and repair the point set (removal of the
     * points outside of the band, of the points, which are not supported by the advected level
     * set, of the points removed by the merge and break-up rules and of the points closer than the
     * minimum spacing). The gaps of the point set are filled by insert_points() from the level set
     * at the end of the time step, which also prints the statistics.
     *
     * @param dof_handler_band Band DoFHandler (all cells with DoFs).
     * @param level_set_band Advected level set on the band.
     * @param n_points_1d Number of Gauss points per direction of the surface quadrature (sets the
     * minimum spacing and the weights of the cells without the zero level set).
     * @param is_cut_cell Cut cells of the advected level set, indexed by the active cell index
     * (locally owned cells).
     */
    Statistics
    locate(const dealii::DoFHandler<dim> &dof_handler_band,
           const VectorType              &level_set_band,
           const unsigned int             n_points_1d,
           const std::vector<bool>       &is_cut_cell);

    /**
     * @brief Seed new points in the gaps of the point set after locate(): the quadrature points of
     * the zero level set of @p level_set on the locally owned cells with DoFs of
     * @p dof_handler_cut (e.g., the reinitialized level set of the cut cells), whose distance to
     * all points exceeds $h / n$, are added. Then, all points are assigned to the cells of
     * @p dof_handler_band again, the unresolved points are updated, and the statistics of the time
     * step are printed. Thus, the gaps are filled from the corrected interface instead of the
     * zero level set of the advected level set.
     *
     * @param dof_handler_cut DoFHandler of the level set (FE_DGQ on the cut cells).
     * @param level_set Level set on the cut cells.
     * @param dof_handler_band Band DoFHandler (all cells with DoFs).
     * @param n_points_1d Number of Gauss points per direction of the surface quadrature of new
     * points.
     * @param excluded_cells Cells, in which no points are inserted (indexed by the active cell
     * index; nullptr: none), e.g., cells with an untrustworthy level set.
     * @param unresolved_buffer If not negative (trusted insertion), no points are inserted in the
     * cells closer than this value times the cell size to an unresolved point (the cells of the
     * subcell distance, see for_each_unresolved_cell()), whose level set represents an unresolved
     * interface. In addition, no points are inserted in the cut cells without usable points (the
     * zero level set there is not supported by points), and no point is inserted, which would be
     * unresolved itself (a point of opposite orientation closer than the unresolved distance).
     * @param interpolation_distance If positive, the gaps between neighboring points closer than
     * this value times the cell size (see pack_interpolated_gap_points(); 2D: along the
     * interface, 3D: across the gap) are filled first by the interpolation between the points
     * instead of the zero level set; the remaining gaps (e.g., at the ends of chains of points)
     * are filled from the zero level set.
     * @param interpolation_max_angle Maximum angle (in degrees) between the normal vectors of the
     * two neighboring points of an interpolated gap (see pack_interpolated_gap_points()).
     * @param level_set_insertion If false, no points are inserted from the zero level set (the
     * gaps are only filled by the interpolation).
     * @param interpolation_fit If true, the gap points of the zero level set are interpolated
     * across the gap between the neighboring points instead of the cubic Hermite interpolation
     * between pairs of points along the interface (always in 3D, see
     * pack_interpolated_gap_points()).
     */
    Statistics
    insert_points(const dealii::DoFHandler<dim> &dof_handler_cut,
                  const VectorType              &level_set,
                  const dealii::DoFHandler<dim> &dof_handler_band,
                  const unsigned int             n_points_1d,
                  const std::vector<bool>       *excluded_cells          = nullptr,
                  const double                   unresolved_buffer       = -1.,
                  const double                   interpolation_distance  = 0.,
                  const double                   interpolation_max_angle = 60.,
                  const bool                     level_set_insertion     = true,
                  const bool                     interpolation_fit       = false);

    /**
     * @brief Return true, if the points have been assigned to the cells since the last seeding or
     * advection.
     */
    bool
    is_located() const;

    /**
     * @brief Write or read the state, which is the same on all processes (restart): the length
     * scale, the number of points per direction and the generation of the points. The points are
     * written cell by cell (get_restart_data(), add_restart_data()).
     */
    template <class Archive>
    void
    serialize(Archive &ar, const unsigned int /*version*/)
    {
      ar & length_scale;
      ar & points_per_direction;
      ar & generation;
    }

    /**
     * @brief Restart: assign the owned points to the locally owned cells of @p triangulation
     * containing them (before Triangulation::save(), see get_restart_data()).
     */
    void
    prepare_for_serialization(const dealii::Triangulation<dim> &triangulation);

    /**
     * @brief Restart: the owned points of a locally owned cell (positions, normal vectors, ids)
     * after prepare_for_serialization().
     */
    std::vector<double>
    get_restart_data(const typename dealii::Triangulation<dim>::cell_iterator &cell) const;

    /**
     * @brief Restart: add the points of a cell (data of get_restart_data()) as owned points of
     * this process. Call finish_restart() after the points of all cells have been added.
     */
    void
    add_restart_data(const std::vector<double> &data);

    /**
     * @brief Restart: sort the owned points by their ids after add_restart_data() (the points
     * are not assigned to the cells, as after seed()).
     */
    void
    finish_restart();

    /**
     * @brief Surface quadrature (unit points, reference weights and reference normal vectors) of
     * the points assigned to a locally owned cell, such that the mapped weights JxW are the
     * weights of the points in real space.
     */
    dealii::NonMatching::ImmersedSurfaceQuadrature<dim>
    get_surface_quadrature(const typename dealii::Triangulation<dim>::cell_iterator &cell) const;

    /**
     * @brief Statistics of the projection of the subcell distance (summed over all processes).
     */
    struct ProjectionStatistics
    {
      /// Number of cells, whose level set is replaced by the projection.
      unsigned int n_cells = 0;

      /// Number of unresolved cells, which keep their level set, since the projection would change
      /// the sign of the advected level set away from the points.
      unsigned int n_rejected_cells = 0;
    };

    /**
     * @brief Function called for each cell of the subcell distance (see for_each_unresolved_cell())
     * with the cell, the FEValues of the iterated Gauss quadrature on the cell and the signed
     * distance at its quadrature points.
     */
    using UnresolvedCellFunction =
      std::function<void(const typename dealii::DoFHandler<dim>::active_cell_iterator &cell,
                         const dealii::FEValues<dim>                                  &fe_values,
                         const std::vector<double>                                    &distances)>;

    /**
     * @brief Cells of the subcell distance and evaluation of the signed distance to the points at
     * the subcell scale: @p function is called for each locally owned cell of @p dof_handler with
     * DoFs, which is closer than @p buffer times the cell size to an unresolved point (a point
     * with a point of opposite orientation closer than the unresolved distance, e.g., both sides
     * of a thin filament), with the signed distance to the points (see signed_distance()) at the
     * points of the iterated Gauss quadrature with $p + 1$ points and @p n_subdivisions
     * subdivisions per direction, which resolves the kink of the distance on the medial axis of a
     * thin filament (the projection onto the continuous space is done by
     * NarrowBandContinuousReinitialization::project_subcell_distance()). A filament is kept, as
     * long as the polynomials of the cells can represent its two zeros (for $p = 2$, down to a
     * width of about $0.2h$).
     *
     * The points only correct the position of the interface: beyond the edges of the patches
     * (e.g., beyond the open end of a chain of points at the tip of a filament), the signed
     * distance takes the sign of @p level_set_advected, and a cell is skipped (rejected), if the
     * signed distance has a different sign than @p level_set_advected at a quadrature point,
     * which is farther than a quarter of the cell size from the points (e.g., one side of a part
     * of a filament, which the level set has lost).
     */
    ProjectionStatistics
    for_each_unresolved_cell(const dealii::Mapping<dim>    &mapping,
                             const dealii::DoFHandler<dim> &dof_handler,
                             const VectorType              &level_set_advected,
                             const double                   buffer,
                             const unsigned int             n_subdivisions,
                             const UnresolvedCellFunction  &function) const;

    /**
     * @brief Return the points owned by this process.
     */
    std::vector<dealii::Point<dim>>
    get_points() const;

    /**
     * @brief Return the unit normal vectors in real space of the points owned by this process.
     */
    std::vector<dealii::Tensor<1, dim>>
    get_normals() const;

    /**
     * @brief Return the flags of the unresolved points owned by this process (valid after the
     * points have been assigned to the cells).
     */
    const std::vector<bool> &
    get_unresolved_flags() const;

  private:
    /// Output stream.
    const dealii::ConditionalOStream pcout;

    /// Id of a point: generation (number of the seeding or insertion), rank of the creating
    /// process, index among the points created by this process in this generation. The
    /// lexicographic order is the order of creation (age).
    using Id = std::array<unsigned int, 3>;

    /// Positions, normal vectors and ids of the points: the points owned by this process (sorted
    /// by their ids), followed by the ghost points.
    std::vector<dealii::Point<dim>> points;
    std::vector<Id>                 ids;

    /// Number of points owned by this process (the first points).
    unsigned int n_owned = 0;

    /// Generation of the points created by the last seeding or insertion.
    unsigned int generation = 0;

    /// Communicator (of the last seeding or assignment).
    MPI_Comm mpi_comm = MPI_COMM_SELF;

    /// Unit normal vectors in real space (advected with the velocity).
    std::vector<dealii::Tensor<1, dim>> normals;

    /**
     * @brief Append the quadrature points of the zero level set of a locally owned cell (positions
     * and normal vectors in real space) to @p data. If @p accept is given, only the points
     * accepted by it are appended.
     */
    template <typename CellIteratorType, typename QuadratureGeneratorType>
    static void
    pack_surface_points(const CellIteratorType                                &cell,
                        QuadratureGeneratorType                               &quadrature_generator,
                        std::vector<double>                                   &data,
                        const std::function<bool(const dealii::Point<dim> &)> &accept = {});

    /**
     * @brief Append the points packed by pack_surface_points() as owned points of a new
     * generation (after the removal of the ghost points). Returns the number of new points of
     * all processes.
     */
    unsigned int
    append_points(const std::vector<double> &local_data);

    /**
     * @brief Remove the ghost points.
     */
    void
    clear_ghosts();

    /**
     * @brief Regions of the locally owned cells with DoFs of @p dof_handler (bounding boxes of
     * tiles of 8^dim cells) of all other processes, enlarged by the ghost distance (collective).
     */
    void
    update_regions(const dealii::DoFHandler<dim> &dof_handler);

    /**
     * @brief Ghost points: copies of the owned points of the other processes within their
     * regions (update_regions()), appended to the owned points (collective). With
     * @p with_approach, the approaches of the flow on both sides of the points (merge and
     * break-up rules) are appended to approach and inner_approach.
     */
    void
    exchange_ghosts(const bool with_approach);

    /**
     * @brief Flags of the ghost points from the flags of the owned points of their owners
     * (@p own_flags of the size n_owned, @p ghost_flags of the number of ghost points; for the
     * ghost points of the last exchange_ghosts(); collective).
     */
    void
    exchange_ghost_flags(const std::vector<char> &own_flags, std::vector<char> &ghost_flags) const;

    /**
     * @brief Hand over the owned points to the processes owning the cells of the band containing
     * them (collective). Points outside of the cells of the band of all processes are removed.
     * The per-point data of the merge rule (approach, convergence, crossed) is handed over with
     * the points. Afterwards, the owned points are sorted by their ids.
     */
    void
    migrate(const dealii::DoFHandler<dim> &dof_handler_band);

    /**
     * @brief Sort the owned points (and their per-point data of the merge rule, if present) by
     * their ids.
     */
    void
    sort_owned_points();

    /**
     * @brief Values of @p level_set_band at the points @p query_points (one per owned point,
     * only for the flagged points) in the cells of the band of all processes: evaluated in the
     * locally owned cells or by the owners of the ghost cells containing them (collective).
     * @p found is set for the points located in a cell of the band.
     */
    void
    evaluate_at_points(const dealii::DoFHandler<dim>         &dof_handler_band,
                       const VectorType                      &level_set_band,
                       const std::vector<dealii::Point<dim>> &query_points,
                       const std::vector<bool>               &flags,
                       std::vector<double>                   &values,
                       std::vector<bool>                     &found) const;

    /**
     * @brief Append the quadrature points of the zero level set of @p level_set on the locally
     * owned cells with DoFs of @p dof_handler, whose distance to all points exceeds
     * h / @p n_points_1d, to @p data (see pack_surface_points()). The ghost values of
     * @p level_set must be up to date.
     */
    void
    pack_gap_points(const dealii::DoFHandler<dim> &dof_handler,
                    const VectorType              &level_set,
                    const unsigned int             n_points_1d,
                    std::vector<double>           &data,
                    const std::vector<bool>       *excluded_cells    = nullptr,
                    unsigned int                  *n_excluded_points = nullptr,
                    const bool                     trusted           = false,
                    const std::vector<double>     *additional_points = nullptr) const;

    /**
     * @brief Gap filling by interpolation (2D): for each owned point $i$, the forward neighbor
     * $j$ along the interface is the nearest point (owned or ghost) with the same orientation
     * (angle between the normal vectors below @p max_angle in degrees, $0 < \alpha_{\max} < 90$,
     * i.e., $\boldsymbol{n}_i \cdot \boldsymbol{n}_j > \cos\alpha_{\max}$) within 60 degrees of
     * the tangent $\boldsymbol{\tau}_i = (-n_{i,y}, n_{i,x})$ and closer than @p search_distance
     * times the cell size. If the distance $L$ to $j$ exceeds $2 h / n$ (i.e., the midpoint is
     * farther than $h / n$ from both points, as for the gap points of the zero level set) and $i$
     * is the backward neighbor of $j$ (mutual neighbors), $\lceil L n / h \rceil - 1$ points are
     * placed on the cubic Hermite curve between $\boldsymbol{x}_i$ and $\boldsymbol{x}_j$ with
     * the tangents $L
     * \boldsymbol{\tau}_i$ and $L \boldsymbol{\tau}_j$ (normal vectors from the derivative of the
     * curve). A new point is only kept, if it is supported by @p level_set (see locate(): $|\phi|
     * \leq c_s h$ in a cell with DoFs of @p dof_handler, and $\phi$ increases along the normal
     * vector), i.e., the interpolation does not restore parts of the interface, which the level set
     * no longer contains (e.g., after a topology change). The new points are appended to @p data
     * (format of pack_surface_points()); collective.
     *
     * Interpolation across the gap (@p fit, or always in 3D): the candidates are the quadrature
     * points of the zero level set of @p level_set farther than $h / n$ from all points (the gaps
     * of pack_gap_points()); only their tangential position is taken from the level set. The
     * neighbors are the points closer than @p search_distance times the cell size with the
     * orientation of the level set within 60 degrees of the tangent plane: the nearest one in
     * each of 2 (2D) or 8 (3D) angular sectors of the tangent plane (the edge of the gap), first
     * in the frame of the normal vector of the level set, then in the frame of their mean normal
     * vector $\boldsymbol{n}_0$ (only neighbors with $\boldsymbol{n}_j \cdot \boldsymbol{n}_0
     * > \cos\alpha_{\max}$); the angle between the normal vectors of two of them must be below
     * @p max_angle. A candidate is only used, if it is enclosed by the sector neighbors (2D:
     * neighbors on both sides; 3D: largest angle between their directions below 180 degrees),
     * i.e., the interpolation does not extrapolate beyond the edge of a point set (e.g., the cap
     * of a retracting filament). For each pair of sector neighbors on opposite sides of the
     * candidate (angle between their directions above 120 degrees), the cubic Hermite curve
     * between them (tangents: projections of the chord onto the tangent planes, scaled to the
     * length of the chord) is evaluated where it passes closest to the candidate; the candidate
     * is moved along $\boldsymbol{n}_0$ to the weighted mean height of these curve points, and its
     * normal vector is the weighted mean of the normal vectors of the curves. In 2D, this is the
     * cubic Hermite interpolation between the two neighbors. In 3D, the candidate is rejected, if
     * the heights of the curves differ by more than $0.02 h$. The candidates, which are not
     * interpolated, are counted in @p n_open_gap_points.
     *
     * @return Number of interpolated points, which are rejected by the support check.
     */
    unsigned int
    pack_interpolated_gap_points(const dealii::DoFHandler<dim> &dof_handler,
                                 const VectorType              &level_set,
                                 const unsigned int             n_points_1d,
                                 const double                   search_distance,
                                 std::vector<double>           &data,
                                 const double                   max_angle         = 60.,
                                 const bool                     fit               = false,
                                 unsigned int                  *n_open_gap_points = nullptr) const;

    /**
     * @brief Flags of the locally owned cells with DoFs of @p dof_handler, which are closer than
     * @p buffer times the cell size to an unresolved point (owned or ghost point; the same
     * criterion as for_each_unresolved_cell()), indexed by the active cell index.
     */
    std::vector<bool>
    find_cells_near_unresolved_points(const dealii::DoFHandler<dim> &dof_handler,
                                      const double                   buffer) const;

    /**
     * @brief Cell of the band containing a point.
     */
    struct Location
    {
      dealii::CellId              cell_id;
      unsigned int                active_cell_index;
      bool                        is_locally_owned;
      dealii::types::subdomain_id subdomain_id;
    };

    /**
     * @brief Cells of the band (locally owned or ghost cells with DoFs) containing the points
     * @p query_points: on the common boundary of several cells, the cell with the smallest CellId
     * (unique on all processes); empty for points outside of these cells.
     */
    static std::vector<std::optional<Location>>
    find_cells(const dealii::DoFHandler<dim>         &dof_handler_band,
               const std::vector<dealii::Point<dim>> &query_points);

    /**
     * @brief Assign the points to the locally owned cells of the band (points_of_cell).
     */
    void
    assign_points_to_cells(const dealii::DoFHandler<dim> &dof_handler_band);

    /**
     * @brief Merge rule: set @p status to 3 for the supported points (status 1), which belong to
     * two parts of the interface, which have collided (see the class documentation).
     *
     * @param dof_handler_band Band DoFHandler.
     * @param level_set_band Advected level set on the band (with ghost values).
     * @param values_at_points Advected level set at the owned points.
     * @param cell_sizes Cell sizes of the cells containing the owned points.
     * @param status Status of the owned points: 1: supported,
     * 2: not supported, 3: collided.
     */
    void
    mark_collided_points(const dealii::DoFHandler<dim> &dof_handler_band,
                         const VectorType              &level_set_band,
                         const std::vector<double>     &values_at_points,
                         const std::vector<double>     &cell_sizes,
                         std::vector<unsigned int>     &status) const;

    /**
     * @brief Mark the unresolved points of the locally owned cells and update the statistics of
     * the cells in last_statistics (number of points, points in cells, which are not cut, cut
     * cells without usable points, unresolved points).
     */
    void
    update_unresolved_points(const dealii::Triangulation<dim> &triangulation,
                             const std::vector<bool>          &is_cut_cell,
                             const MPI_Comm                    mpi_comm);

    /**
     * @brief Print last_statistics.
     */
    void
    print_statistics() const;

    /// Statistics of the last time step.
    Statistics last_statistics;

    /// Indices of the points assigned to the locally owned cells, indexed by the active cell
    /// index.
    std::vector<std::vector<unsigned int>> points_of_cell;

    /// Points of the locally owned cells with a point of opposite orientation closer than the
    /// unresolved distance (not used in the surface quadrature).
    std::vector<bool> is_unresolved;

    /// Distance relative to the cell size, below which points of opposite orientation are not
    /// used (unresolved interface).
    const double unresolved_distance;

    /// Maximum magnitude of the advected level set at a supported point relative to the cell
    /// size.
    const double support_tolerance;

    /// Merge distance relative to the cell size (zero: no merge rule).
    const double merge_distance;

    /// Number of points removed by the minimum spacing since the last output of the statistics
    /// (the statistics are only printed in update steps).
    unsigned int n_spacing_removed_since_output = 0;

    /// Radius of the patches of the subcell distance relative to h / n.
    const double patch_radius;

    /// Distance relative to the maximum cell size of the band, within which the points of the
    /// other processes are stored as ghost points.
    const double ghost_distance;

    /// Regions of the other processes (enlarged by the ghost distance) and their ranks.
    std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>> remote_regions;

    /// Owned points sent as ghost points to each process and ranges of the ghost points received
    /// from each process (last exchange_ghosts()).
    std::map<unsigned int, std::vector<unsigned int>>             ghost_send_indices;
    std::map<unsigned int, std::pair<unsigned int, unsigned int>> ghost_ranges;

    /// Restart: owned points of the locally owned cells (prepare_for_serialization()).
    std::map<dealii::CellId, std::vector<unsigned int>> restart_points_of_cell;

    /// Number of points per direction of the seeding and insertion (set by seed() and locate()).
    unsigned int points_per_direction = 1;

    /// Measure of the zero level set of the advected level set in the locally owned cells of the
    /// band (indexed by the active cell index, computed in locate()).
    std::vector<double> cell_interface_measure;

    /// Length scale of the finite differences of the velocity (minimum cell size at the seeding).
    double length_scale = 1.;

    /// Per-point data of the merge and break-up rules of the owned points (computed in advect(),
    /// handed over with the points, empty after the seeding; during the rules, approach and
    /// inner_approach are followed by the values of the ghost points).
    ///
    /// Approach of the flow on the outer side of each point within the last time step.
    std::vector<double> approach;

    /// Convergence ratio of the flow on the outer side of each point: positive part of the normal
    /// velocity difference over the length scale divided by the magnitude of the velocity
    /// difference (merge rule, computed in advect(), empty after the seeding).
    std::vector<double> convergence;

    /// Approach of the flow on the inner side of each point within the last time step and its
    /// convergence ratio (break-up rule, computed in advect(), empty after the seeding).
    std::vector<double> inner_approach;
    std::vector<double> inner_convergence;

    /// Points, which have crossed a line of converging characteristics within the last time step
    /// (break-up rule, computed in advect(), empty after the seeding).
    std::vector<bool> crossed;

    /// The points are assigned to the cells.
    bool located = false;
  };
} // namespace MeltPoolDG::LevelSet

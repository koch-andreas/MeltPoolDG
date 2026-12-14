#pragma once

#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/lac/vector.h>

#include <deal.II/numerics/rtree.h>

#include <meltpooldg/compressible_flow/interface_velocity_data.hpp>

#include <array>
#include <optional>
#include <utility>
#include <vector>

namespace MeltPoolDG::Multiphase
{
  /**
   * @brief Extension of the interface normal velocity, given at scattered interface sample
   * points (e.g. the interface quadrature points of the flow solver, see InterfaceVelocityData),
   * to a velocity field in the neighborhood of the interface.
   *
   * For a point @f$\boldsymbol{x}@f$ the extension evaluates
   * @f[
   *   \boldsymbol{u}(\boldsymbol{x}) = V(\boldsymbol{y})\,\bar{\boldsymbol{n}}(\boldsymbol{y}),
   * @f]
   * where @f$\boldsymbol{y}@f$ is the closest point of @f$\boldsymbol{x}@f$ on a moving least
   * squares (MLS) reconstruction of the interface, @f$\bar{\boldsymbol{n}}@f$ the MLS normal
   * and @f$V = \bar{\boldsymbol{v}}\cdot\bar{\boldsymbol{n}}@f$ the normal component of a
   * weighted least squares fit @f$\bar{\boldsymbol{v}}@f$ of the sample velocity vectors in the
   * tangential coordinates around @f$\boldsymbol{y}@f$. The velocity is thus constant along the
   * normal direction and has no tangential component. Optionally (constructor parameter), the
   * extension is the fitted velocity vector @f$\bar{\boldsymbol{v}}(\boldsymbol{y})@f$ itself.
   *
   * Fitting the velocity vectors instead of the sample normal velocities makes the result
   * insensitive to errors of the sample normals: for the interface quadrature points of a
   * piecewise linear level set, the normals have errors of O(h), which vary from cell to cell,
   * while the velocity vector of a uniform flow is exact. If only normal velocities are given
   * (InterfaceVelocityData::velocities empty), the sample velocity vectors are the normal
   * velocities times the sample normals.
   *
   * The MLS reconstruction around a point @f$\boldsymbol{y}@f$ uses all samples within the
   * support radius @f$R@f$ with the weights @f$\omega_k = w_k\,W(|\boldsymbol{p}_k -
   * \boldsymbol{y}|/R)@f$, where @f$w_k@f$ is the integration weight of the sample and @f$W@f$
   * the Wendland @f$C^2@f$ function. The interface is locally the plane through the weighted
   * centroid of the samples with the normalized weighted mean normal. Since the weights vanish
   * smoothly at the boundary of the support, the extension is smooth in @f$\boldsymbol{x}@f$
   * (apart from switches of the fit degree, see below), which keeps difference quotients of the
   * velocity bounded.
   *
   * The closest point, i.e. the point of the MLS interface with @f$\boldsymbol{x} -
   * \boldsymbol{y}@f$ parallel to @f$\bar{\boldsymbol{n}}(\boldsymbol{y})@f$, is computed by
   * alternating a step along the tangential component of @f$\boldsymbol{x} - \boldsymbol{y}@f$
   * (with a secant estimate of the step length and backtracking, so that this residual decreases)
   * and a projection onto the MLS interface, starting from the sample closest to
   * @f$\boldsymbol{x}@f$.
   *
   * The fit of the velocity is a polynomial of degree @p fit_degree (0, 1 or 2) in the
   * tangential coordinates. If the samples around the closest point do not determine the
   * polynomial (too few samples or ill-conditioned), the degree is reduced.
   *
   * The sample normals may have either orientation, as long as it is consistent; the velocity
   * @f$V\bar{\boldsymbol{n}}@f$ does not depend on it.
   *
   * The samples of all processes are gathered on every process, so that the extension can be
   * evaluated anywhere. The samples are sorted by their coordinates, so that the result does
   * not depend on the partitioning.
   *
   * The time of the function is ignored, i.e. the velocity is frozen between calls of update().
   * Without samples the velocity is zero.
   *
   * @note The evaluation keeps a cache of the most recently evaluated points, since value() is
   * typically called once per component for the same point. Therefore, the evaluation is not
   * thread-safe.
   */
  template <int dim, typename number = double>
  class InterfaceVelocityExtension : public dealii::Function<dim>
  {
  public:
    /**
     * @brief Result of the evaluation at a point.
     */
    struct EvaluationResult
    {
      /// Closest point on the MLS interface.
      dealii::Point<dim> closest_point;
      /// MLS unit normal at the closest point (orientation of the sample normals).
      dealii::Tensor<1, dim> normal;
      /// Fitted velocity vector at the closest point.
      dealii::Tensor<1, dim> fitted_velocity;
      /// Normal component of the fitted velocity at the closest point (with respect to @p normal).
      double normal_velocity = 0.;
      /// Degree of the fit that was used (may be smaller than the requested one).
      unsigned int fit_degree = 0;
    };

    /**
     * @brief Constructor.
     *
     * @param support_radius Radius of the support of the MLS weight function; it should contain
     * the samples of about two cells around a point of the interface, e.g. twice the cell size.
     * @param fit_degree Polynomial degree of the fit of the velocity (0, 1 or 2).
     * @param normal_component_only If true, the extension is the normal component of the fitted
     * velocity times the MLS normal; otherwise the fitted velocity vector itself (also constant
     * along the normal; exact for a uniform flow, independent of the errors of the normals).
     */
    InterfaceVelocityExtension(const double       support_radius,
                               const unsigned int fit_degree            = 2,
                               const bool         normal_component_only = true);

    /**
     * @brief Replace the samples by the ones in @p data, gathered from all processes of
     * @p mpi_comm.
     */
    void
    update(const InterfaceVelocityData<dim, number> &data, const MPI_Comm mpi_comm);

    /**
     * @brief Declare the plane $x_d = c$ with the direction @p direction $d$ and the coordinate
     * @p coordinate $c$ a symmetry plane of the flow, e.g. the symmetry plane of a half domain.
     *
     * In update(), the samples closer to the plane than the support radius are mirrored at the
     * plane (point, normal and velocity), so that the fit near the plane is not one-sided and the
     * extended velocity is symmetric, i.e. its component normal to the plane vanishes on the
     * plane. With several planes, the mirrored samples are mirrored at the following planes, too
     * (corners of a quarter domain).
     */
    void
    add_symmetry_plane(const unsigned int direction, const double coordinate);

    /**
     * @brief Number of samples (of all processes, including the mirrored samples, see
     * add_symmetry_plane()).
     */
    unsigned int
    n_samples() const;

    /**
     * @brief Support radius of the MLS weight function.
     */
    double
    get_support_radius() const;

    /**
     * @brief Closest point, normal and fitted normal velocity for the point @p x.
     */
    EvaluationResult
    evaluate(const dealii::Point<dim> &x) const;

    /**
     * @brief Extended velocity at the point @p x.
     */
    dealii::Tensor<1, dim>
    velocity(const dealii::Point<dim> &x) const;

    double
    value(const dealii::Point<dim> &p, const unsigned int component = 0) const override;

    void
    vector_value(const dealii::Point<dim> &p, dealii::Vector<double> &values) const override;

  private:
    struct Frame
    {
      dealii::Point<dim>     centroid;
      dealii::Tensor<1, dim> normal;
      bool                   is_valid = false;
    };

    /**
     * @brief Collect the samples within the support radius around @p y, together with their
     * MLS weights, in @p neighbors (sorted by the sample index).
     */
    void
    collect_neighbors(const dealii::Point<dim> &y) const;

    /**
     * @brief Weighted centroid and normalized weighted mean normal of the samples around @p y.
     */
    Frame
    compute_frame(const dealii::Point<dim> &y) const;

    /**
     * @brief Project the point @p z onto the MLS interface along the MLS normal.
     */
    std::pair<dealii::Point<dim>, Frame>
    project_to_interface(const dealii::Point<dim> &z) const;

    /**
     * @brief Weighted least squares fit of the velocity vector of the samples around the point
     * @p y of the interface with the normal @p normal. Returns the value at @p y and the degree
     * used.
     */
    std::pair<dealii::Tensor<1, dim>, unsigned int>
    fit_velocity(const dealii::Point<dim> &y, const dealii::Tensor<1, dim> &normal) const;

    const double       support_radius;
    const unsigned int fit_degree;
    const bool         normal_component_only;

    /// Symmetry planes (direction, coordinate), see add_symmetry_plane().
    std::vector<std::pair<unsigned int, double>> symmetry_planes;

    std::vector<dealii::Point<dim>>     points;
    std::vector<dealii::Tensor<1, dim>> normals;
    std::vector<dealii::Tensor<1, dim>> velocities;
    std::vector<double>                 weights;

    dealii::RTree<std::pair<dealii::Point<dim>, unsigned int>> tree;

    static constexpr unsigned int cache_size = 4;
    mutable std::array<std::pair<dealii::Point<dim>, dealii::Tensor<1, dim>>, cache_size> cache;
    mutable unsigned int n_cached   = 0;
    mutable unsigned int next_cache = 0;

    /// Point and closest point of the last evaluation (starting point of the next one).
    struct LastEvaluation
    {
      dealii::Point<dim> x;
      dealii::Point<dim> y;
      Frame              frame;
    };
    mutable std::optional<LastEvaluation> last_evaluation;

    mutable std::vector<std::pair<dealii::Point<dim>, unsigned int>> candidates;
    mutable std::vector<std::pair<unsigned int, double>>             neighbors;
  };
} // namespace MeltPoolDG::Multiphase

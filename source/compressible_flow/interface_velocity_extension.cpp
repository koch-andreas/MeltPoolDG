#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/utilities.h>

#include <meltpooldg/compressible_flow/interface_velocity_extension.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include <tuple>

namespace MeltPoolDG::Multiphase
{
  namespace
  {
    /**
     * Wendland C^2 function with support [0, 1].
     */
    double
    wendland_c2(const double q)
    {
      if (q >= 1.)
        return 0.;
      const double a = 1. - q;
      return a * a * a * a * (4. * q + 1.);
    }

    /**
     * Orthonormal basis of the tangent space of the unit normal @p n.
     */
    template <int dim>
    std::array<dealii::Tensor<1, dim>, (dim > 1 ? dim - 1 : 0)>
    tangent_basis(const dealii::Tensor<1, dim> &n)
    {
      std::array<dealii::Tensor<1, dim>, (dim > 1 ? dim - 1 : 0)> t;
      if constexpr (dim == 2)
        {
          t[0][0] = -n[1];
          t[0][1] = n[0];
        }
      else if constexpr (dim == 3)
        {
          // coordinate axis least aligned with n
          unsigned int axis = 0;
          for (unsigned int d = 1; d < dim; ++d)
            if (std::abs(n[d]) < std::abs(n[axis]))
              axis = d;
          dealii::Tensor<1, dim> e;
          e[axis] = 1.;
          t[0]    = e - (e * n) * n;
          t[0] /= t[0].norm();
          t[1] = dealii::cross_product_3d(n, t[0]);
        }
      return t;
    }

    /**
     * Monomials of total degree <= @p degree in the tangential coordinates @p s.
     */
    template <std::size_t n_tangent>
    void
    evaluate_basis(const std::array<double, n_tangent> &s,
                   const unsigned int                   degree,
                   std::vector<double>                 &basis)
    {
      basis.clear();
      basis.push_back(1.);
      if (degree >= 1)
        for (unsigned int i = 0; i < n_tangent; ++i)
          basis.push_back(s[i]);
      if (degree >= 2)
        for (unsigned int i = 0; i < n_tangent; ++i)
          for (unsigned int j = i; j < n_tangent; ++j)
            basis.push_back(s[i] * s[j]);
    }
  } // namespace

  template <int dim, typename number>
  InterfaceVelocityExtension<dim, number>::InterfaceVelocityExtension(
    const double       support_radius,
    const unsigned int fit_degree,
    const bool         normal_component_only)
    : dealii::Function<dim>(dim)
    , support_radius(support_radius)
    , fit_degree(fit_degree)
    , normal_component_only(normal_component_only)
  {
    AssertThrow(support_radius > 0., dealii::ExcMessage("The support radius must be positive."));
    AssertThrow(fit_degree <= 2, dealii::ExcMessage("The fit degree must be 0, 1 or 2."));
  }

  template <int dim, typename number>
  void
  InterfaceVelocityExtension<dim, number>::update(const InterfaceVelocityData<dim, number> &data,
                                                  const MPI_Comm mpi_comm)
  {
    constexpr unsigned int stride = 3 * dim + 2;

    AssertDimension(data.points.size(), data.size());
    AssertDimension(data.normals.size(), data.size());
    AssertDimension(data.weights.size(), data.size());

    std::vector<double> local;
    local.reserve(stride * data.size());
    for (unsigned int k = 0; k < data.size(); ++k)
      {
        for (unsigned int d = 0; d < dim; ++d)
          local.push_back(data.points[k][d]);
        for (unsigned int d = 0; d < dim; ++d)
          local.push_back(data.normals[k][d]);
        local.push_back(data.normal_velocities[k]);
        local.push_back(data.weights[k]);
        for (unsigned int d = 0; d < dim; ++d)
          local.push_back(data.velocities.empty() ? data.normal_velocities[k] * data.normals[k][d] :
                                                    data.velocities[k][d]);
      }

    const std::vector<std::vector<double>> gathered =
      dealii::Utilities::MPI::all_gather(mpi_comm, local);

    std::vector<double> all;
    for (const auto &v : gathered)
      all.insert(all.end(), v.begin(), v.end());
    const unsigned int n = all.size() / stride;

    // sort the samples lexicographically, so that the result is independent of the partitioning
    std::vector<unsigned int> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](const unsigned int a, const unsigned int b) {
      return std::lexicographical_compare(all.begin() + a * stride,
                                          all.begin() + (a + 1) * stride,
                                          all.begin() + b * stride,
                                          all.begin() + (b + 1) * stride);
    });

    points.resize(n);
    normals.resize(n);
    velocities.resize(n);
    weights.resize(n);
    for (unsigned int k = 0; k < n; ++k)
      {
        const double *sample = all.data() + order[k] * stride;
        for (unsigned int d = 0; d < dim; ++d)
          {
            points[k][d]  = sample[d];
            normals[k][d] = sample[dim + d];
          }
        for (unsigned int d = 0; d < dim; ++d)
          velocities[k][d] = sample[2 * dim + 2 + d];
        weights[k] = sample[2 * dim + 1];
      }

    // mirror the samples close to the symmetry planes (samples on a plane are not mirrored)
    for (const auto &[direction, coordinate] : symmetry_planes)
      {
        const unsigned int n_current = points.size();
        for (unsigned int k = 0; k < n_current; ++k)
          {
            const double distance = points[k][direction] - coordinate;
            if (std::abs(distance) < support_radius and std::abs(distance) > 1e-12 * support_radius)
              {
                dealii::Point<dim>     point    = points[k];
                dealii::Tensor<1, dim> normal   = normals[k];
                dealii::Tensor<1, dim> velocity = velocities[k];
                point[direction]                = coordinate - distance;
                normal[direction]               = -normal[direction];
                velocity[direction]             = -velocity[direction];
                points.push_back(point);
                normals.push_back(normal);
                velocities.push_back(velocity);
                weights.push_back(weights[k]);
              }
          }
      }

    std::vector<std::pair<dealii::Point<dim>, unsigned int>> indexed_points(points.size());
    for (unsigned int k = 0; k < points.size(); ++k)
      indexed_points[k] = {points[k], k};
    tree = dealii::pack_rtree(indexed_points);

    n_cached = 0;
    last_evaluation.reset();
    next_cache = 0;
  }

  template <int dim, typename number>
  void
  InterfaceVelocityExtension<dim, number>::add_symmetry_plane(const unsigned int direction,
                                                              const double       coordinate)
  {
    AssertIndexRange(direction, dim);
    symmetry_planes.emplace_back(direction, coordinate);
  }

  template <int dim, typename number>
  unsigned int
  InterfaceVelocityExtension<dim, number>::n_samples() const
  {
    return points.size();
  }

  template <int dim, typename number>
  double
  InterfaceVelocityExtension<dim, number>::get_support_radius() const
  {
    return support_radius;
  }

  template <int dim, typename number>
  void
  InterfaceVelocityExtension<dim, number>::collect_neighbors(const dealii::Point<dim> &y) const
  {
    dealii::Point<dim> lower = y, upper = y;
    for (unsigned int d = 0; d < dim; ++d)
      {
        lower[d] -= support_radius;
        upper[d] += support_radius;
      }
    const dealii::BoundingBox<dim> box({lower, upper});

    candidates.clear();
    tree.query(boost::geometry::index::intersects(box), std::back_inserter(candidates));

    neighbors.clear();
    for (const auto &[point, k] : candidates)
      {
        const double omega = weights[k] * wendland_c2(point.distance(y) / support_radius);
        if (omega > 0.)
          neighbors.emplace_back(k, omega);
      }
    std::sort(neighbors.begin(), neighbors.end());
  }

  template <int dim, typename number>
  typename InterfaceVelocityExtension<dim, number>::Frame
  InterfaceVelocityExtension<dim, number>::compute_frame(const dealii::Point<dim> &y) const
  {
    collect_neighbors(y);

    Frame                  frame;
    double                 sum_omega = 0.;
    dealii::Tensor<1, dim> sum_points;
    dealii::Tensor<1, dim> sum_normals;
    for (const auto &[k, omega] : neighbors)
      {
        sum_omega += omega;
        sum_points += omega * (points[k] - y);
        sum_normals += omega * normals[k];
      }

    const double norm = sum_normals.norm();
    if (sum_omega > 0. and norm > 1e-12 * sum_omega)
      {
        frame.centroid = y + sum_points / sum_omega;
        frame.normal   = sum_normals / norm;
        frame.is_valid = true;
      }
    return frame;
  }

  template <int dim, typename number>
  std::pair<dealii::Point<dim>, typename InterfaceVelocityExtension<dim, number>::Frame>
  InterfaceVelocityExtension<dim, number>::project_to_interface(const dealii::Point<dim> &z) const
  {
    constexpr unsigned int max_iterations = 50;

    dealii::Point<dim> y = z;
    Frame              frame;
    for (unsigned int it = 0; it < max_iterations; ++it)
      {
        frame = compute_frame(y);
        if (not frame.is_valid)
          return {y, frame};

        const double offset = (y - frame.centroid) * frame.normal;
        y -= offset * frame.normal;
        // the frame changes by O(offset) with the last correction: it is not recomputed
        if (std::abs(offset) <=
            1e-12 * support_radius + 4. * std::numeric_limits<double>::epsilon() * y.norm())
          return {y, frame};
      }
    return {y, compute_frame(y)};
  }

  template <int dim, typename number>
  std::pair<dealii::Tensor<1, dim>, unsigned int>
  InterfaceVelocityExtension<dim, number>::fit_velocity(const dealii::Point<dim>     &y,
                                                        const dealii::Tensor<1, dim> &normal) const
  {
    constexpr std::size_t n_tangent = dim > 1 ? dim - 1 : 0;

    collect_neighbors(y);
    const unsigned int m = neighbors.size();
    // no sample with a positive weight (e.g. y is farther than the support radius from all
    // samples): use the velocity of the closest sample
    if (m == 0)
      {
        candidates.clear();
        tree.query(boost::geometry::index::nearest(y, 1), std::back_inserter(candidates));
        return {velocities[candidates[0].second], 0};
      }

    // weighted right-hand sides, one per velocity component
    std::array<std::vector<double>, dim> rhs;
    for (unsigned int d = 0; d < dim; ++d)
      rhs[d].resize(m);
    for (unsigned int i = 0; i < m; ++i)
      {
        const auto [k, omega] = neighbors[i];
        for (unsigned int d = 0; d < dim; ++d)
          rhs[d][i] = std::sqrt(omega) * velocities[k][d];
      }

    const auto tangents = tangent_basis<dim>(normal);

    std::vector<double> basis;
    for (int degree = (n_tangent > 0 ? fit_degree : 0); degree > 0; --degree)
      {
        // weighted design matrix, stored by columns
        std::vector<std::vector<double>> columns;
        for (unsigned int i = 0; i < m; ++i)
          {
            const auto [k, omega] = neighbors[i];
            std::array<double, n_tangent> s;
            for (unsigned int d = 0; d < n_tangent; ++d)
              s[d] = (points[k] - y) * tangents[d] / support_radius;
            evaluate_basis(s, degree, basis);
            if (columns.empty())
              columns.resize(basis.size(), std::vector<double>(m));
            for (unsigned int j = 0; j < basis.size(); ++j)
              columns[j][i] = std::sqrt(omega) * basis[j];
          }

        // QR decomposition by the modified Gram-Schmidt method
        const unsigned int               p = columns.size();
        std::vector<std::vector<double>> r(p, std::vector<double>(p, 0.));
        bool                             has_full_rank = true;
        for (unsigned int j = 0; j < p and has_full_rank; ++j)
          {
            const double column_norm = std::sqrt(
              std::inner_product(columns[j].begin(), columns[j].end(), columns[j].begin(), 0.));
            for (unsigned int i = 0; i < j; ++i)
              {
                r[i][j] =
                  std::inner_product(columns[i].begin(), columns[i].end(), columns[j].begin(), 0.);
                for (unsigned int l = 0; l < m; ++l)
                  columns[j][l] -= r[i][j] * columns[i][l];
              }
            r[j][j] = std::sqrt(
              std::inner_product(columns[j].begin(), columns[j].end(), columns[j].begin(), 0.));
            if (not(r[j][j] > 1e-6 * column_norm))
              has_full_rank = false;
            else
              for (unsigned int l = 0; l < m; ++l)
                columns[j][l] /= r[j][j];
          }
        if (not has_full_rank)
          continue;

        // solve R c = Q^T b for each component; all monomials but the constant one vanish at y
        dealii::Tensor<1, dim> u;
        std::vector<double>    c(p);
        for (unsigned int d = 0; d < dim; ++d)
          {
            for (unsigned int j = 0; j < p; ++j)
              c[j] = std::inner_product(columns[j].begin(), columns[j].end(), rhs[d].begin(), 0.);
            for (int j = p - 1; j >= 0; --j)
              {
                for (unsigned int i = j + 1; i < p; ++i)
                  c[j] -= r[j][i] * c[i];
                c[j] /= r[j][j];
              }
            u[d] = c[0];
          }
        return {u, degree};
      }

    // weighted mean
    dealii::Tensor<1, dim> sum;
    double                 sum_omega = 0.;
    for (const auto &[k, omega] : neighbors)
      {
        sum += omega * velocities[k];
        sum_omega += omega;
      }
    return {sum / sum_omega, 0};
  }

  template <int dim, typename number>
  typename InterfaceVelocityExtension<dim, number>::EvaluationResult
  InterfaceVelocityExtension<dim, number>::evaluate(const dealii::Point<dim> &x) const
  {
    constexpr unsigned int max_iterations              = 100;
    constexpr unsigned int max_backtracking_iterations = 30;

    EvaluationResult result;
    result.closest_point = x;
    if (points.empty())
      return result;

    const double tolerance =
      1e-12 * support_radius + 4. * std::numeric_limits<double>::epsilon() * x.norm();

    // start from the closest point of the previously evaluated point, if it is close to x (e.g.
    // for difference quotients or the stages of a Runge-Kutta method), otherwise from the
    // projection of the sample closest to x
    dealii::Point<dim> y;
    Frame              frame;
    if (last_evaluation and x.distance(last_evaluation->x) < 0.25 * support_radius)
      {
        y     = last_evaluation->y;
        frame = last_evaluation->frame;
      }
    else
      {
        candidates.clear();
        tree.query(boost::geometry::index::nearest(x, 1), std::back_inserter(candidates));
        std::tie(y, frame) = project_to_interface(candidates[0].first);
      }
    if (not frame.is_valid)
      {
        // isolated sample: use its data (the candidates are overwritten by the neighbor search)
        candidates.clear();
        tree.query(boost::geometry::index::nearest(x, 1), std::back_inserter(candidates));
        const unsigned int k   = candidates[0].second;
        result.closest_point   = points[k];
        result.normal          = normals[k];
        result.fitted_velocity = velocities[k];
        result.normal_velocity = velocities[k] * normals[k];
        return result;
      }

    // find the point y of the MLS interface with x - y parallel to the MLS normal, i.e. with a
    // vanishing tangential residual, by steps along the residual; the step length is adapted by
    // a secant estimate of the change of the residual (it is about 1 - alpha * distance / radius
    // of curvature) and reduced, if the residual does not decrease
    const auto residual = [&x](const dealii::Point<dim> &y, const Frame &frame) {
      const dealii::Tensor<1, dim> d = x - y;
      return d - (d * frame.normal) * frame.normal;
    };

    dealii::Tensor<1, dim> step  = residual(y, frame);
    double                 alpha = 1.;
    for (unsigned int it = 0; it < max_iterations and step.norm() > tolerance; ++it)
      {
        bool is_accepted = false;
        for (unsigned int l = 0; l < max_backtracking_iterations; ++l)
          {
            const auto [y_trial, frame_trial] = project_to_interface(y + alpha * step);
            if (not frame_trial.is_valid)
              {
                alpha *= 0.5;
                continue;
              }
            const dealii::Tensor<1, dim> step_trial = residual(y_trial, frame_trial);

            // secant estimate of the optimal step length
            const double q             = (step_trial * step) / step.norm_square();
            const double alpha_optimal = q < 1. ? alpha / (1. - q) : 4. * alpha;

            if (step_trial.norm() < step.norm())
              {
                y           = y_trial;
                frame       = frame_trial;
                step        = step_trial;
                alpha       = std::clamp(alpha_optimal, 0.25 * alpha, 4. * alpha);
                is_accepted = true;
                break;
              }
            alpha = std::clamp(alpha_optimal, 1e-3 * alpha, 0.5 * alpha);
          }
        if (not is_accepted)
          break;
      }

    result.closest_point = y;
    result.normal        = frame.normal;
    last_evaluation      = LastEvaluation{x, y, frame};

    std::tie(result.fitted_velocity, result.fit_degree) = fit_velocity(y, frame.normal);
    result.normal_velocity                              = result.fitted_velocity * frame.normal;
    return result;
  }

  template <int dim, typename number>
  dealii::Tensor<1, dim>
  InterfaceVelocityExtension<dim, number>::velocity(const dealii::Point<dim> &x) const
  {
    for (unsigned int i = 0; i < n_cached; ++i)
      if (cache[i].first == x)
        return cache[i].second;

    const EvaluationResult       result = evaluate(x);
    const dealii::Tensor<1, dim> u =
      normal_component_only ? result.normal_velocity * result.normal : result.fitted_velocity;

    cache[next_cache] = {x, u};
    next_cache        = (next_cache + 1) % cache_size;
    n_cached          = std::min(n_cached + 1, cache_size);
    return u;
  }

  template <int dim, typename number>
  double
  InterfaceVelocityExtension<dim, number>::value(const dealii::Point<dim> &p,
                                                 const unsigned int        component) const
  {
    AssertIndexRange(component, dim);
    return velocity(p)[component];
  }

  template <int dim, typename number>
  void
  InterfaceVelocityExtension<dim, number>::vector_value(const dealii::Point<dim> &p,
                                                        dealii::Vector<double>   &values) const
  {
    AssertDimension(values.size(), dim);
    const auto u = velocity(p);
    for (unsigned int d = 0; d < dim; ++d)
      values[d] = u[d];
  }

  template class InterfaceVelocityExtension<1, double>;
  template class InterfaceVelocityExtension<2, double>;
  template class InterfaceVelocityExtension<3, double>;
} // namespace MeltPoolDG::Multiphase

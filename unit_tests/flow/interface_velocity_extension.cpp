/**
 * @file interface_velocity_extension.cpp
 * @brief Unit tests of the extension of the interface normal velocity (InterfaceVelocityExtension).
 */

#include <gtest/gtest.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/utilities.h>

#include <deal.II/lac/vector.h>

#include <meltpooldg/compressible_flow/interface_velocity_data.hpp>
#include <meltpooldg/compressible_flow/interface_velocity_extension.hpp>

#include <cmath>
#include <functional>
#include <random>
#include <vector>

namespace
{
  using namespace MeltPoolDG::Multiphase;
  using dealii::Point;
  using dealii::Tensor;

  /**
   * Distribute the samples round-robin among the processes.
   */
  template <int dim>
  void
  add_sample(InterfaceVelocityData<dim, double> &data,
             const unsigned int                  k,
             const Point<dim>                   &point,
             const Tensor<1, dim>               &normal,
             const double                        normal_velocity,
             const double                        weight,
             const MPI_Comm                      mpi_comm)
  {
    if (k % dealii::Utilities::MPI::n_mpi_processes(mpi_comm) ==
        dealii::Utilities::MPI::this_mpi_process(mpi_comm))
      data.push_back(point, normal, normal_velocity, weight);
  }

  /**
   * Samples at the two Gauss points of the arcs of length about h of a circle (a gas bubble: the
   * normal points out of the liquid, i.e. towards the center), with the normal velocity u0 * n
   * plus uniformly distributed noise of the amplitude @p noise.
   */
  InterfaceVelocityData<2, double>
  circle_samples(const Point<2>     &center,
                 const double        radius,
                 const double        h,
                 const Tensor<1, 2> &u0,
                 const double        noise,
                 const MPI_Comm      mpi_comm)
  {
    InterfaceVelocityData<2, double>       data;
    const unsigned int                     n_arcs = std::ceil(2. * M_PI * radius / h);
    const double                           dtheta = 2. * M_PI / n_arcs;
    std::mt19937                           generator(42);
    std::uniform_real_distribution<double> distribution(-1., 1.);
    unsigned int                           k = 0;
    for (unsigned int i = 0; i < n_arcs; ++i)
      for (const double xi : {-1. / std::sqrt(3.), 1. / std::sqrt(3.)})
        {
          const double       theta = (i + 0.5 + 0.5 * xi) * dtheta + 0.1;
          const Tensor<1, 2> e_r({std::cos(theta), std::sin(theta)});
          const Tensor<1, 2> normal = -e_r;
          add_sample<2>(data,
                        k++,
                        center + radius * e_r,
                        normal,
                        u0 * normal + noise * distribution(generator),
                        0.5 * radius * dtheta,
                        mpi_comm);
        }
    return data;
  }

  /**
   * Exact extension of the velocity u0 * n of the circle: (u0 * e_r) e_r.
   */
  Tensor<1, 2>
  exact_circle_velocity(const Point<2> &x, const Point<2> &center, const Tensor<1, 2> &u0)
  {
    const Tensor<1, 2> e_r = (x - center) / (x - center).norm();
    return (u0 * e_r) * e_r;
  }

  /**
   * Samples on a grid of spacing h on the plane through @p origin with the normal @p normal and
   * the normal velocity @p normal_velocity(tangential coordinates).
   */
  template <int dim>
  InterfaceVelocityData<dim, double>
  plane_samples(const Point<dim>                                                 &origin,
                const Tensor<1, dim>                                             &normal,
                const std::array<Tensor<1, dim>, dim - 1>                        &tangents,
                const double                                                      h,
                const int                                                         n,
                const std::function<double(const std::array<double, dim - 1> &)> &normal_velocity,
                const MPI_Comm                                                    mpi_comm)
  {
    InterfaceVelocityData<dim, double> data;
    unsigned int                       k = 0;
    if constexpr (dim == 2)
      {
        for (int i = -n; i <= n; ++i)
          {
            const std::array<double, 1> s{{(i + 0.3) * h}};
            add_sample<dim>(
              data, k++, origin + s[0] * tangents[0], normal, normal_velocity(s), h, mpi_comm);
          }
      }
    else
      {
        for (int i = -n; i <= n; ++i)
          for (int j = -n; j <= n; ++j)
            {
              const std::array<double, 2> s{{(i + 0.3) * h, (j - 0.2) * h}};
              add_sample<dim>(data,
                              k++,
                              origin + s[0] * tangents[0] + s[1] * tangents[1],
                              normal,
                              normal_velocity(s),
                              h * h,
                              mpi_comm);
            }
      }
    return data;
  }

  // ------------------------------------------------------------------------------------------

  TEST(InterfaceVelocityExtension, EmptyDataGivesZeroVelocity)
  {
    InterfaceVelocityExtension<2> extension(0.1);
    extension.update(InterfaceVelocityData<2, double>(), MPI_COMM_WORLD);
    EXPECT_EQ(extension.n_samples(), 0u);
    const auto u = extension.velocity(Point<2>(0.3, 0.4));
    EXPECT_EQ(u.norm(), 0.);
  }

  TEST(InterfaceVelocityExtension, PlaneQuadraticVelocityIsExact2D)
  {
    const double                      h = 0.02;
    const Tensor<1, 2>                normal({1. / std::sqrt(5.), 2. / std::sqrt(5.)});
    const std::array<Tensor<1, 2>, 1> tangents{{Tensor<1, 2>({-normal[1], normal[0]})}};
    const Point<2>                    origin(0.4, 0.3);
    const auto                        V = [](const std::array<double, 1> &s) {
      return 0.3 + 0.7 * s[0] - 2. * s[0] * s[0];
    };

    for (const unsigned int degree : {1u, 2u})
      {
        InterfaceVelocityExtension<2> extension(2. * h, degree);
        extension.update(plane_samples<2>(origin, normal, tangents, h, 30, V, MPI_COMM_WORLD),
                         MPI_COMM_WORLD);
        EXPECT_EQ(extension.n_samples(), 61u);

        double max_error_point = 0., max_error_velocity = 0.;
        for (const double s : {-0.2, -0.05, 0., 0.013, 0.17})
          for (const double d : {-3. * h, -0.5 * h, 0., 0.7 * h, 3. * h})
            {
              const Point<2> y      = origin + s * tangents[0];
              const auto     result = extension.evaluate(y + d * normal);
              max_error_point       = std::max(max_error_point, result.closest_point.distance(y));
              // for the linear fit, only the linear part of V is reproduced
              const double V_exact = degree == 2 ? V({{s}}) : 0.3 + 0.7 * s;
              const auto   u       = extension.velocity(y + d * normal);
              if (degree == 2)
                max_error_velocity = std::max(max_error_velocity, (u - V_exact * normal).norm());
              EXPECT_EQ(result.fit_degree, degree);
              EXPECT_NEAR(result.normal * normal, 1., 1e-14);
            }
        EXPECT_LT(max_error_point, 1e-12);
        EXPECT_LT(max_error_velocity, 1e-12);
      }

    // a linear velocity is reproduced by the linear fit
    {
      const auto V_linear = [](const std::array<double, 1> &s) { return 0.3 + 0.7 * s[0]; };
      InterfaceVelocityExtension<2> extension(2. * h, 1);
      extension.update(plane_samples<2>(origin, normal, tangents, h, 30, V_linear, MPI_COMM_WORLD),
                       MPI_COMM_WORLD);
      for (const double s : {-0.2, 0., 0.17})
        {
          const auto u = extension.velocity(origin + s * tangents[0] + 1.5 * h * normal);
          EXPECT_LT((u - V_linear({{s}}) * normal).norm(), 1e-12);
        }
    }
  }

  TEST(InterfaceVelocityExtension, PlaneQuadraticVelocityIsExact3D)
  {
    const double h = 0.05;
    Tensor<1, 3> normal({1., -2., 2.});
    normal /= normal.norm();
    Tensor<1, 3> t0({2., 1., 0.});
    t0 /= t0.norm();
    const std::array<Tensor<1, 3>, 2> tangents{{t0, dealii::cross_product_3d(normal, t0)}};
    const Point<3>                    origin(0.1, 0.2, 0.3);
    const auto                        V = [](const std::array<double, 2> &s) {
      return 0.3 + 0.7 * s[0] - 0.4 * s[1] + 1.5 * s[0] * s[0] - 2. * s[0] * s[1] +
             0.5 * s[1] * s[1];
    };

    InterfaceVelocityExtension<3> extension(2. * h, 2);
    extension.update(plane_samples<3>(origin, normal, tangents, h, 10, V, MPI_COMM_WORLD),
                     MPI_COMM_WORLD);
    EXPECT_EQ(extension.n_samples(), 441u);

    for (const double s0 : {-0.2, 0., 0.13})
      for (const double s1 : {-0.1, 0.07})
        for (const double d : {-2. * h, 0., 1.3 * h})
          {
            const Point<3> y      = origin + s0 * tangents[0] + s1 * tangents[1];
            const auto     result = extension.evaluate(y + d * normal);
            EXPECT_LT(result.closest_point.distance(y), 1e-12);
            EXPECT_EQ(result.fit_degree, 2u);
            EXPECT_LT((extension.velocity(y + d * normal) - V({{s0, s1}}) * normal).norm(), 1e-12);
          }
  }

  TEST(InterfaceVelocityExtension, CircleNormalVelocityOfTranslation)
  {
    const Point<2>     center(0.5, 0.5);
    const double       radius = 0.25;
    const Tensor<1, 2> u0({1., 0.3});

    std::vector<double> errors;
    for (const double h : {1. / 40., 1. / 80.})
      {
        InterfaceVelocityExtension<2> extension(2. * h);
        extension.update(circle_samples(center, radius, h, u0, 0., MPI_COMM_WORLD), MPI_COMM_WORLD);

        double max_error = 0., max_error_point = 0.;
        for (unsigned int i = 0; i < 97; ++i)
          for (const double d : {-3. * h, -h, 0., 0.4 * h, 3. * h})
            {
              const double       theta = 2. * M_PI * i / 97.;
              const Tensor<1, 2> e_r({std::cos(theta), std::sin(theta)});
              const Point<2>     x = center + (radius + d) * e_r;
              max_error =
                std::max(max_error,
                         (extension.velocity(x) - exact_circle_velocity(x, center, u0)).norm());
              max_error_point =
                std::max(max_error_point,
                         extension.evaluate(x).closest_point.distance(center + radius * e_r));
            }
        errors.push_back(max_error / u0.norm());
        std::cout << "h = " << h << ": max rel. velocity error " << errors.back()
                  << ", max closest point error " << max_error_point << std::endl;
        EXPECT_LT(errors.back(), 1e-3);
        // the MLS interface is offset from the circle by O(R^2 / radius)
        EXPECT_LT(max_error_point, 0.1 * h);
      }
    // convergence (first order: the error of the mean normal of the discrete samples is
    // proportional to the support radius / radius)
    EXPECT_LT(errors[1], errors[0] / 2.);
  }

  TEST(InterfaceVelocityExtension, PolygonWithUniformVelocity)
  {
    // samples on the chords of an inscribed polygon with the chord normals, as for the interface
    // quadrature points of a piecewise linear level set; the flow is uniform
    const Point<2>     center(0.5, 0.5);
    const double       radius = 0.25;
    const Tensor<1, 2> u0({1., 0.3});

    for (const double h : {1. / 20., 1. / 40.})
      {
        InterfaceVelocityData<2, double> vector_data, scalar_data;
        const unsigned int               n_chords = std::ceil(2. * M_PI * radius / h);
        unsigned int                     k        = 0;
        for (unsigned int i = 0; i < n_chords; ++i)
          {
            const double   theta_0 = 2. * M_PI * i / n_chords + 0.1;
            const double   theta_1 = 2. * M_PI * (i + 1) / n_chords + 0.1;
            const Point<2> a =
              center + radius * Tensor<1, 2>({std::cos(theta_0), std::sin(theta_0)});
            const Point<2> b =
              center + radius * Tensor<1, 2>({std::cos(theta_1), std::sin(theta_1)});
            Tensor<1, 2> normal({b[1] - a[1], a[0] - b[0]}); // towards the center
            normal /= normal.norm();
            for (const double xi : {0.5 - 0.5 / std::sqrt(3.), 0.5 + 0.5 / std::sqrt(3.)})
              {
                const Point<2> p = a + xi * (b - a);
                const double   w = 0.5 * a.distance(b);
                if (k % dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) ==
                    dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD))
                  {
                    vector_data.push_back(p, normal, u0 * normal, w, u0);
                    scalar_data.push_back(p, normal, u0 * normal, w);
                  }
                ++k;
              }
          }

        InterfaceVelocityExtension<2> vector_extension(2. * h), scalar_extension(2. * h);
        vector_extension.update(vector_data, MPI_COMM_WORLD);
        scalar_extension.update(scalar_data, MPI_COMM_WORLD);

        double max_error_vector = 0., max_error_scalar = 0.;
        for (unsigned int i = 0; i < 397; ++i)
          {
            const double       theta = 2. * M_PI * i / 397.;
            const Tensor<1, 2> e_r({std::cos(theta), std::sin(theta)});
            const Point<2>     x     = center + (radius + 0.5 * h) * e_r;
            const auto         exact = exact_circle_velocity(x, center, u0);
            max_error_vector =
              std::max(max_error_vector, (vector_extension.velocity(x) - exact).norm());
            max_error_scalar =
              std::max(max_error_scalar, (scalar_extension.velocity(x) - exact).norm());
          }
        std::cout << "polygon h = " << h << ": max rel. error with velocity vectors "
                  << max_error_vector / u0.norm() << ", with normal velocities "
                  << max_error_scalar / u0.norm() << std::endl;
        EXPECT_LT(max_error_vector, 0.5 * max_error_scalar);
        EXPECT_LT(max_error_vector, 1e-2 * u0.norm());

        // the extension of the full velocity vector is exact for the uniform flow
        InterfaceVelocityExtension<2> full_extension(2. * h, 2, false);
        full_extension.update(vector_data, MPI_COMM_WORLD);
        double max_error_full = 0.;
        for (unsigned int i = 0; i < 97; ++i)
          for (const double d : {-3. * h, 0., 2. * h, 1.})
            {
              const double       theta = 2. * M_PI * i / 97.;
              const Tensor<1, 2> e_r({std::cos(theta), std::sin(theta)});
              max_error_full =
                std::max(max_error_full,
                         (full_extension.velocity(center + (radius + d) * e_r) - u0).norm());
            }
        EXPECT_LT(max_error_full, 1e-12);
      }
  }

  TEST(InterfaceVelocityExtension, DifferenceQuotientsAreBounded)
  {
    const Point<2>     center(0.5, 0.5);
    const double       radius = 0.25;
    const Tensor<1, 2> u0({1., 0.3});
    const double       h = 1. / 40.;

    InterfaceVelocityExtension<2> extension(2. * h);
    extension.update(circle_samples(center, radius, h, u0, 0., MPI_COMM_WORLD), MPI_COMM_WORLD);

    // central differences as in the narrow band (delta = 1e-4 * length scale) along an arc,
    // sampled finer than the sample spacing, compared with the exact gradient
    double max_error = 0., max_difference = 0.;
    for (const double d : {-2. * h, 0., 1.5 * h})
      for (unsigned int i = 0; i < 2000; ++i)
        {
          const double       theta = 2. * M_PI * i / 2000.;
          const Tensor<1, 2> e_r({std::cos(theta), std::sin(theta)});
          const Point<2>     x = center + (radius + d) * e_r;

          for (unsigned int j = 0; j < 2; ++j)
            {
              Tensor<1, 2> delta;
              delta[j] = 1.;

              Tensor<1, 2> fd_fine, fd_coarse, exact;
              for (unsigned int i_c = 0; i_c < 2; ++i_c)
                {
                  const auto fd = [&](const double eps) {
                    return (extension.value(x + eps * delta, i_c) -
                            extension.value(x - eps * delta, i_c)) /
                           (2. * eps);
                  };
                  fd_fine[i_c]     = fd(1e-4 * h);
                  fd_coarse[i_c]   = fd(1e-2 * h);
                  const double eps = 1e-6;
                  exact[i_c]       = (exact_circle_velocity(x + eps * delta, center, u0)[i_c] -
                                exact_circle_velocity(x - eps * delta, center, u0)[i_c]) /
                               (2. * eps);
                }
              max_error      = std::max(max_error, (fd_fine - exact).norm());
              max_difference = std::max(max_difference, (fd_fine - fd_coarse).norm());
            }
        }
    const double gradient_scale = u0.norm() / radius;
    std::cout << "max error of the difference quotients / (|u0| / r): "
              << max_error / gradient_scale
              << ", max difference fine/coarse: " << max_difference / gradient_scale << std::endl;
    EXPECT_LT(max_error, 0.05 * gradient_scale);
    EXPECT_LT(max_difference, 1e-3 * gradient_scale);
  }

  TEST(InterfaceVelocityExtension, NoiseIsNotAmplified)
  {
    const Point<2>     center(0.5, 0.5);
    const double       radius = 0.25;
    const Tensor<1, 2> u0({1., 0.3});
    const double       h     = 1. / 40.;
    const double       noise = 1e-3 * u0.norm();

    InterfaceVelocityExtension<2> extension(2. * h);
    extension.update(circle_samples(center, radius, h, u0, noise, MPI_COMM_WORLD), MPI_COMM_WORLD);

    double max_error = 0.;
    for (unsigned int i = 0; i < 397; ++i)
      {
        const double       theta = 2. * M_PI * i / 397.;
        const Tensor<1, 2> e_r({std::cos(theta), std::sin(theta)});
        const Point<2>     x = center + (radius + 0.5 * h) * e_r;
        max_error            = std::max(max_error,
                             (extension.velocity(x) - exact_circle_velocity(x, center, u0)).norm());
      }
    std::cout << "max error with noise / noise amplitude: " << max_error / noise << std::endl;
    EXPECT_LT(max_error, 2. * noise);
  }

  TEST(InterfaceVelocityExtension, FarField)
  {
    const Point<2>     center(0.5, 0.5);
    const double       radius = 0.25;
    const Tensor<1, 2> u0({1., 0.3});
    const double       h = 1. / 40.;

    InterfaceVelocityExtension<2> extension(2. * h);
    extension.update(circle_samples(center, radius, h, u0, 0., MPI_COMM_WORLD), MPI_COMM_WORLD);

    // points far outside (beyond the radius of curvature) and close to the center
    for (const double distance : {0.03, 0.1, 0.6, 1.5, 10.})
      for (unsigned int i = 0; i < 13; ++i)
        {
          const double       theta = 2. * M_PI * i / 13.;
          const Tensor<1, 2> e_r({std::cos(theta), std::sin(theta)});
          const Point<2>     x = center + distance * e_r;
          const auto         u = extension.velocity(x);
          EXPECT_TRUE(std::isfinite(u[0]) and std::isfinite(u[1]));
          // close to the center, the direction to the closest point is sensitive to the
          // deviation of the MLS interface from the circle
          const double tolerance = (distance < 0.05 ? 1e-2 : 1e-3) * u0.norm();
          EXPECT_LT((u - exact_circle_velocity(x, center, u0)).norm(), tolerance)
            << "distance " << distance << ", theta " << theta;
        }
  }

  TEST(InterfaceVelocityExtension, IndependentOfPartitioning)
  {
    const Point<2>     center(0.5, 0.5);
    const double       radius = 0.25;
    const Tensor<1, 2> u0({1., 0.3});
    const double       h = 1. / 40.;

    InterfaceVelocityExtension<2> distributed(2. * h);
    distributed.update(circle_samples(center, radius, h, u0, 1e-3, MPI_COMM_WORLD), MPI_COMM_WORLD);
    InterfaceVelocityExtension<2> serial(2. * h);
    serial.update(circle_samples(center, radius, h, u0, 1e-3, MPI_COMM_SELF), MPI_COMM_SELF);
    EXPECT_EQ(distributed.n_samples(), serial.n_samples());

    for (unsigned int i = 0; i < 31; ++i)
      {
        const double       theta = 2. * M_PI * i / 31.;
        const Tensor<1, 2> e_r({std::cos(theta), std::sin(theta)});
        const Point<2>     x = center + (radius + 0.3 * h) * e_r;
        const auto         u = distributed.velocity(x);
        EXPECT_EQ(u, serial.velocity(x));
        for (unsigned int d = 0; d < 2; ++d)
          EXPECT_EQ(dealii::Utilities::MPI::max(u[d], MPI_COMM_WORLD),
                    dealii::Utilities::MPI::min(u[d], MPI_COMM_WORLD));
      }
  }

  TEST(InterfaceVelocityExtension, ComponentsAndCache)
  {
    const Point<2>     center(0.5, 0.5);
    const double       radius = 0.25;
    const Tensor<1, 2> u0({1., 0.3});
    const double       h = 1. / 40.;

    InterfaceVelocityExtension<2> extension(2. * h);
    extension.update(circle_samples(center, radius, h, u0, 0., MPI_COMM_WORLD), MPI_COMM_WORLD);

    // more points than the cache holds, evaluated alternately
    std::vector<Point<2>>     xs;
    std::vector<Tensor<1, 2>> reference;
    for (unsigned int i = 0; i < 7; ++i)
      {
        xs.emplace_back(0.5 + 0.27 * std::cos(i), 0.5 + 0.27 * std::sin(i));
        const auto result = extension.evaluate(xs.back());
        reference.push_back(result.normal_velocity * result.normal);
      }
    dealii::Vector<double> values(2);
    for (unsigned int round = 0; round < 3; ++round)
      for (unsigned int i = 0; i < xs.size(); ++i)
        {
          const unsigned int j = (i * 3 + round) % xs.size();
          extension.vector_value(xs[j], values);
          for (unsigned int d = 0; d < 2; ++d)
            {
              EXPECT_EQ(extension.value(xs[j], d), reference[j][d]);
              EXPECT_EQ(values[d], reference[j][d]);
            }
        }

    // a new update invalidates the cache
    extension.update(circle_samples(center, radius, h, 2. * u0, 0., MPI_COMM_WORLD),
                     MPI_COMM_WORLD);
    EXPECT_NEAR(extension.value(xs[0], 0), 2. * reference[0][0], 1e-12);
  }
  TEST(InterfaceVelocityExtension, SymmetryPlane)
  {
    // horizontal interface y = 0.3 with a symmetric velocity field (u_x odd and u_y even in x):
    // the samples of x > 0 and the symmetry plane x = 0 give the same extension as the samples of
    // both sides
    const double       h = 0.02;
    const Tensor<1, 2> normal({0., 1.});
    const auto         velocity = [](const double x) {
      return Tensor<1, 2>({std::sin(3. * x), 0.3 + std::cos(5. * x)});
    };
    const MPI_Comm mpi_comm = MPI_COMM_WORLD;

    InterfaceVelocityData<2, double> data_half, data_full;
    unsigned int                     k = 0;
    for (int i = -20; i < 20; ++i)
      for (const double xi : {-1. / std::sqrt(3.), 1. / std::sqrt(3.)})
        {
          const double   x = (i + 0.5 + 0.5 * xi) * h;
          const Point<2> point(x, 0.3);
          const auto     u = velocity(x);
          if (k % dealii::Utilities::MPI::n_mpi_processes(mpi_comm) ==
              dealii::Utilities::MPI::this_mpi_process(mpi_comm))
            {
              data_full.push_back(point, normal, u * normal, 0.5 * h, u);
              if (x > 0.)
                data_half.push_back(point, normal, u * normal, 0.5 * h, u);
            }
          ++k;
        }

    for (const bool normal_component_only : {false, true})
      {
        InterfaceVelocityExtension<2> extension_half(2. * h, 2, normal_component_only);
        InterfaceVelocityExtension<2> extension_full(2. * h, 2, normal_component_only);
        extension_half.add_symmetry_plane(0, 0.);
        extension_half.update(data_half, mpi_comm);
        extension_full.update(data_full, mpi_comm);
        // the samples closer to the plane than the support radius are mirrored
        EXPECT_EQ(extension_half.n_samples(), 40u + 4u);
        EXPECT_EQ(extension_full.n_samples(), 80u);

        for (const double x : {0., 0.003, 0.01, 0.035, 0.1})
          for (const double d : {-0.7 * h, 0., 1.3 * h})
            {
              const Point<2> p(x, 0.3 + d);
              const auto     u_half = extension_half.velocity(p);
              const auto     u_full = extension_full.velocity(p);
              EXPECT_LT((u_half - u_full).norm(), 1e-12);
              if (x == 0.)
                {
                  EXPECT_LT(std::abs(u_half[0]), 1e-14);
                }
            }
      }

    // without the symmetry plane, the one-sided fit at the plane has a horizontal component
    {
      InterfaceVelocityExtension<2> extension(2. * h, 2, false);
      extension.update(data_half, mpi_comm);
      EXPECT_GT(std::abs(extension.velocity(Point<2>(0., 0.3))[0]), 1e-6);
    }
  }
} // namespace

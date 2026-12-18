#include <deal.II/base/exceptions.h>
#include <deal.II/base/geometry_info.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>

#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/exceptions.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/non_matching/quadrature_generator.h>

#include <meltpooldg/level_set/closest_point_search.hpp>

#include <cmath>

namespace MeltPoolDG::LevelSet
{
  using namespace dealii;

  template <int dim, typename number>
  ClosestPointSearch<dim, number>::ClosestPointSearch(const DoFHandler<dim> &dof_handler,
                                                      const VectorType      &level_set,
                                                      const unsigned int     max_newton_iterations,
                                                      const number           newton_tolerance)
    : fe(dof_handler.get_fe())
    , max_newton_iterations(max_newton_iterations)
    , newton_tolerance(newton_tolerance)
  {
    // The quadrature points of the zero-isosurface of the level set are the starting points of
    // Newton's method. 2 * (fe.degree + 1) quadrature points are used to ensure a good
    // starting point for the Newton iteration.
    //
    const hp::QCollection<1> quadrature_interface(QGauss<1>(2 * (fe.degree + 1)));
    NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(quadrature_interface,
                                                                       dof_handler,
                                                                       level_set);

    // 1) collect the locally owned cut cells
    std::vector<CutCell> local_cut_cells;
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned())
          continue;

        quadrature_generator.generate(cell);
        const auto &interface_points = quadrature_generator.get_surface_quadrature().get_points();
        if (interface_points.empty())
          continue;

        const Point<dim> origin = cell->vertex(0);
        const number     size   = cell->minimum_vertex_distance();
        for (const unsigned int v : cell->vertex_indices())
          Assert(cell->vertex(v).distance(origin + size * GeometryInfo<dim>::unit_cell_vertex(v)) <
                   1e-10 * size,
                 dealii::ExcMessage(
                   "The closest-point search requires axis-aligned square/cubic cells."));

        Vector<number> dof_values(fe.n_dofs_per_cell());
        cell->get_dof_values(level_set, dof_values);

        local_cut_cells.push_back({origin, size, dof_values, interface_points});
      }

    // 2) gather the cut cells of all processes
    for (const auto &cells :
         Utilities::MPI::all_gather(dof_handler.get_mpi_communicator(), local_cut_cells))
      cut_cells.insert(cut_cells.end(), cells.begin(), cells.end());
  }

  template <int dim, typename number>
  bool
  ClosestPointSearch<dim, number>::has_interface() const
  {
    return not cut_cells.empty();
  }

  template <int dim, typename number>
  number
  ClosestPointSearch<dim, number>::distance(const Point<dim> &x) const
  {
    number min_distance = std::numeric_limits<number>::infinity();

    for (const CutCell &cell : cut_cells)
      {
        // Skip the cell if it is farther away than the closest point found so far
        const Point<dim> x_unit = cell.to_unit(x);
        const number     distance_to_cell_box =
          cell.size * x_unit.distance(GeometryInfo<dim>::project_to_unit_cell(x_unit));

        if (distance_to_cell_box < min_distance)
          min_distance = std::min(min_distance, distance_to_interface_in_cell(cell, x));
      }

    return min_distance;
  }

  template <int dim, typename number>
  number
  ClosestPointSearch<dim, number>::distance_to_interface_in_cell(const CutCell    &cell,
                                                                 const Point<dim> &x_real) const
  {
    // Maximum length of a Newton step in unit coordinates.
    // Note that this parameter is intended not to be changed by the user, since it is only used
    // to avoid divergence of the Newton iteration.
    constexpr number max_step = 0.5;

    // The search is performed in unit coordinates: since the cell is a cube, distances are only
    // scaled by the cell size.
    const Point<dim> x = cell.to_unit(x_real);

    // start from the nearest interface point
    Point<dim> y = *std::min_element(cell.interface_points.begin(),
                                     cell.interface_points.end(),
                                     [&x](const Point<dim> &a, const Point<dim> &b) {
                                       return x.distance_square(a) < x.distance_square(b);
                                     });

    number lambda   = 0.; // Lagrange multiplier
    number distance = std::numeric_limits<number>::infinity();

    for (unsigned int iteration = 0; iteration < max_newton_iterations; ++iteration)
      {
        // level set and its derivatives at y
        number         value = 0.;
        Tensor<1, dim> gradient;
        Tensor<2, dim> hessian;
        for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
          {
            value += cell.dof_values[i] * fe.shape_value(i, y);
            gradient += cell.dof_values[i] * fe.shape_grad(i, y);
            hessian += cell.dof_values[i] * fe.shape_grad_grad(i, y);
          }
        if (gradient.norm() == 0.)
          break;

        // Distance to y plus the (first-order) distance of y to the zero level set, since y is not
        // exactly located on the zero level set.
        distance = std::min(distance, x.distance(y) + std::abs(value) / gradient.norm());

        // The initial value of lambda follows from the product of the gradient with
        // y - x + lambda * gradient = 0.
        if (iteration == 0)
          lambda = (x - y) * gradient / gradient.norm_square();

        // Newton's method for the unknowns y and lambda:
        //   y - x + lambda * gradient = 0   (rows 0 to dim - 1)
        //   value                     = 0   (row dim)
        LAPACKFullMatrix<number> jacobian(dim + 1, dim + 1);
        Vector<number>           rhs(dim + 1);
        for (unsigned int i = 0; i < dim; ++i)
          {
            for (unsigned int j = 0; j < dim; ++j)
              jacobian(i, j) = (i == j ? 1. : 0.) + lambda * hessian[i][j];

            jacobian(i, dim) = gradient[i];
            jacobian(dim, i) = gradient[i];
            rhs(i)           = -(y[i] - x[i] + lambda * gradient[i]);
          }
        rhs(dim) = -value;

        // The matrix is singular if x is the center of curvature, e.g., the center of a circle: all
        // points in the neighborhood of y are equally close.
        try
          {
            jacobian.compute_lu_factorization();
          }
        catch (const LACExceptions::ExcSingular &)
          {
            break;
          }
        jacobian.solve(rhs); // rhs now contains the steps of y and lambda

        Tensor<1, dim> step;
        for (unsigned int i = 0; i < dim; ++i)
          step[i] = rhs(i);
        number lambda_step = rhs(dim);

        // limit the step length
        if (step.norm() > max_step)
          {
            lambda_step *= max_step / step.norm();
            step *= max_step / step.norm();
          }
        lambda += lambda_step;

        // stay inside the cell
        const Point<dim> y_old = y;
        y                      = GeometryInfo<dim>::project_to_unit_cell(y + step);

        if (y.distance(y_old) < newton_tolerance)
          break;
      }

    return cell.size * distance;
  }

  template class ClosestPointSearch<1, double>;
  template class ClosestPointSearch<2, double>;
  template class ClosestPointSearch<3, double>;
} // namespace MeltPoolDG::LevelSet

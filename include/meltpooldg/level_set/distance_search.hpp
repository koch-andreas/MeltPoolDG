#pragma once

#include <deal.II/base/point.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <vector>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Class for the computation of the closest distance of arbitrary points in the domain
   * to the zero-isosurface of a continuous level-set field (FE_Q) on a mesh of axis-aligned
   * square/cubic cells.
   *
   * Currently, the cells with an interface (cut cells) are gathered from all processes,
   * i.e., every process holds the complete discrete interface. The distances are
   * computed by Newton's method, similar to
   *
   * Saye, R. (2014). High-order methods for computing distances to implicitly defined surfaces.
   * Communications in Applied Mathematics and Computational Science, 9(1), 107-141.
   */
  template <int dim, typename number>
  class DistanceSearch
  {
  public:
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    /**
     * @brief Constructor.
     *
     * @param dof_handler DoFHandler of the continuous level-set.
     * @param level_set Level-set DoF-vector.
     * @param max_newton_iterations Maximum number of Newton iterations per cut cell.
     * @param newton_tolerance Tolerance of the Newton update of the closest point in unit
     * coordinates of the cell, i.e., relative to the cell size.
     *
     * @throws Asserts if a cut cell is not an axis-aligned square/cube.
     */
    DistanceSearch(const dealii::DoFHandler<dim> &dof_handler,
                   const VectorType              &level_set,
                   const unsigned int             max_newton_iterations,
                   const number                   newton_tolerance);

    /**
     * @brief Checks whether the level-set has a zero level-set on any process.
     *
     * @return True if there is a zero level-set at least in one element, false otherwise.
     */
    bool
    has_interface() const;

    /**
     * @brief Compute the closest distance of the point @p x to the zero-isosurface of the level-set.
     *
     * @param x Point in the domain.
     *
     * @return Closest distance of the point @p x to the zero-isosurface of the level-set.
     *
     * @note The function returns infinity, if the level-set has no zero-isosurface on any process.
     */
    number
    distance(const dealii::Point<dim> &x) const;

  private:
    /**
     * @brief Container with the relevant data of a square/cubic cell with an interface (cut cell)
     * which is needed for the closest point search.
     */
    struct CutCell
    {
      /// Coordinates of the vertex 0 of the cell (corner with the algebraically smallest
      /// coordinates). It is the point that maps to (0,..,0) in the reference space of the cell,
      /// where the cell becomes [0,1]^dim.
      dealii::Point<dim> origin;

      /// Edge length of the square/cubic cell.
      number size;

      /// Nodal values of the level-set for the cell.
      std::vector<number> dof_values;

      /// Points on the zero level-set in unit coordinates (potential starting points of Newton's
      /// method).
      std::vector<dealii::Point<dim>> interface_points;

      /**
       * @brief Map a point from real to unit coordinates.
       *
       * The Newton search is performed in unit coordinates,
       * since the cell is a square/cube and distances are only scaled by the cell size.
       */
      dealii::Point<dim>
      to_unit(const dealii::Point<dim> &x) const
      {
        return dealii::Point<dim>((x - origin) / size);
      }

      /**
       * @brief Serialize or deserialize the cell with Boost.
       *
       * This function is called by Utilities::MPI::all_gather() to exchange the cut cells between
       * the processes. Depending on the type of @p ar, the operator & writes the members to
       * the archive (sending) or reads them from it (receiving).
       *
       * @note Every data member of this struct must be listed here. Otherwise, it is not
       * communicated.
       *
       * @param ar Boost archive used for serialization or deserialization.
       */
      template <typename Archive>
      void
      serialize(Archive &ar, const unsigned int /*version*/)
      {
        ar &origin &size &dof_values &interface_points;
      }
    };

    /**
     * @brief Distance of the point @p x to the zero-isosurface of the level-set in the cell @p cell.
     *
     * The closest point $\boldsymbol{y}$ minimizes $\frac{1}{2} |\boldsymbol{x} -
     * \boldsymbol{y}|^2$ subject to $\phi(\boldsymbol{y}) = 0$, i.e., it solves
     *
     * $\boldsymbol{y} - \boldsymbol{x} + \lambda \nabla \phi(\boldsymbol{y}) = \boldsymbol{0}$ and
     * $\phi(\boldsymbol{y}) = 0$.
     *
     * Newton's method is started from the nearest interface point of the cell and its iterates are
     * restricted to the cell.
     */
    number
    distance_to_interface_in_cell(const CutCell &cell, const dealii::Point<dim> &x) const;

    /// Finite element of the level-set.
    const dealii::FiniteElement<dim> &fe;

    /// Maximum number of Newton iterations per cut cell.
    const unsigned int max_newton_iterations;

    /// Tolerance of the Newton update of the closest point in unit coordinates of the cell.
    const number newton_tolerance;

    /// Data of the cut cells of all processes, which is relevant for the closest point search.
    /// The data is gathered from all processes.
    std::vector<CutCell> cut_cells;
  };
} // namespace MeltPoolDG::LevelSet

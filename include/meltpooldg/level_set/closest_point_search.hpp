#pragma once

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/point.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/numerics/rtree.h>

#include <meltpooldg/level_set/closest_point_tools.hpp>

#include <memory>
#include <utility>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Distance of arbitrary points to the zero level set of a continuous level set
   * (FE_Q, parallelepiped cells) on the whole domain.
   *
   * On construction, the polynomials and the quadrature points of the zero level set of all cells
   * with an interface (cut cells) are gathered from all processes, i.e., every process holds the
   * complete discrete interface. The interface is small compared to the domain.
   *
   * The distance of a point $\boldsymbol{x}$ is the minimum of the distances to the zero level set
   * of the polynomials of the cut cells, $\min_K \mathrm{dist}(\boldsymbol{x}, \Gamma_h \cap K)$,
   * where the closest point in a cell is computed by Newton's method
   * (ClosestPointTools::search_closest_point()). The cells of the nearest quadrature points of the
   * zero level set are searched first. Then, all cut cells, whose bounding box is closer than the
   * minimum distance found so far, are searched, so that the result does not depend on the choice
   * of the first candidates.
   */
  template <int dim, typename number>
  class ClosestPointSearch
  {
  public:
    using VectorType  = dealii::LinearAlgebra::distributed::Vector<number>;
    using CutCellData = ClosestPointTools::CutCellData<dim, number>;

    /**
     * @brief Gather the cut cells of all processes (collective).
     *
     * @param dof_handler DoFHandler of the level set (FE_Q).
     * @param level_set Level set (with ghost values of the locally owned cells).
     * @param n_points_1d Number of Gauss points per direction of the quadrature of the zero level
     * set, which provides the starting points of the closest-point search.
     */
    ClosestPointSearch(const dealii::DoFHandler<dim> &dof_handler,
                       const VectorType              &level_set,
                       const unsigned int             n_points_1d);

    /**
     * @brief Whether the level set has a zero level set on any process.
     */
    bool
    has_interface() const;

    /**
     * @brief Distance of @p x to the zero level set.
     *
     * @param x Point.
     *
     * @return Distance to the zero level set or infinity if there is none.
     */
    number
    distance(const dealii::Point<dim> &x) const;

    /**
     * @brief Data of the gathered cut cells.
     */
    const std::vector<CutCellData> &
    get_cut_cells() const;

  private:
    using BoxTree = decltype(dealii::pack_rtree(
      std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>>()));
    using PointTree =
      decltype(dealii::pack_rtree(std::vector<std::pair<dealii::Point<dim>, unsigned int>>()));

    /// Polynomial basis of the cut cells (lexicographic numbering).
    std::unique_ptr<ClosestPointTools::TensorProductBasis<dim>> basis;

    /// Gathered cut cells.
    std::vector<CutCellData> cut_cells;

    /// Bounding boxes of the cut cells.
    std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>> boxes;

    /// R-trees of the bounding boxes of the cut cells and of the quadrature points of the zero
    /// level set.
    BoxTree   box_tree;
    PointTree point_tree;
  };
} // namespace MeltPoolDG::LevelSet

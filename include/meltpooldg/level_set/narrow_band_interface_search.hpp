#pragma once

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/numerics/rtree.h>

#include <meltpooldg/level_set/narrow_band_closest_point_tools.hpp>

#include <memory>
#include <utility>
#include <vector>

namespace MeltPoolDG::LevelSet
{
  /**
   * @brief Closest-point search on the discrete interface of the cut cells of all processes in
   * the region of the locally owned cells of a given DoFHandler (e.g., the candidate cells of the
   * semi-Lagrangian advection).
   *
   * The data of the cut cells (affine map, DoF values of the FE_DGQ level set and the quadrature
   * points of the discrete interface) are exchanged between the processes, whose regions (the
   * locally owned cells with DoFs of the region DoFHandler, enlarged by the search radius)
   * intersect the cut cell. The interface is small compared to the domain.
   *
   * The closest point of a point x is searched among the cut cells of the nearest quadrature
   * points of the interface (see NarrowBand::internal::n_nearest_interface_points()).
   *
   * @note The search requires parallelepiped cells and nodal tensor-product elements (FE_DGQ) on
   * the cut cells.
   */
  template <int dim, typename number>
  class NarrowBandInterfaceSearch
  {
  public:
    using VectorType  = dealii::LinearAlgebra::distributed::Vector<number>;
    using CutCellData = NarrowBand::internal::CutCellData<dim, number>;

    /**
     * @brief Closest point on the discrete interface.
     */
    struct ClosestPoint
    {
      /// Closest point (iterate of the closest-point search in the cut cell).
      dealii::Point<dim> point;

      /// Estimate of the distance $|\boldsymbol{x} - \boldsymbol{y}| + |\phi_h(\boldsymbol{y})|
      /// / |\nabla \phi_h(\boldsymbol{y})|$ of the closest-point search.
      number distance = 0.;

      /// Level set and its gradient at the closest point.
      number                         value = 0.;
      dealii::Tensor<1, dim, number> gradient;

      /// Index of the cut cell (see get_cut_cells()).
      unsigned int cell = 0;
    };

    /**
     * @brief Gather the cut cells (collective).
     *
     * @param dof_handler_cut Cut DoFHandler (FE_DGQ on the cut cells, see
     * NarrowBand::ActiveFEIndex::cut).
     * @param level_set_cut Level set on the cut cells.
     * @param dof_handler_region DoFHandler, whose locally owned cells with DoFs define the region
     * of the search of this process.
     * @param search_radius_factor Enlargement of the region relative to the maximum cell size of
     * the region.
     */
    NarrowBandInterfaceSearch(const dealii::DoFHandler<dim> &dof_handler_cut,
                              const VectorType              &level_set_cut,
                              const dealii::DoFHandler<dim> &dof_handler_region,
                              const double                   search_radius_factor);

    /**
     * @brief Whether any process has an interface (consistent on all processes).
     */
    bool
    has_global_interface() const;

    /**
     * @brief Whether cut cells are located in the region of this process.
     */
    bool
    has_interface() const;

    /**
     * @brief Closest point of @p x on the discrete interface (requires has_interface()).
     */
    ClosestPoint
    closest_point(const dealii::Point<dim> &x) const;

    /**
     * @brief Index of the cut cell containing @p x (tolerance $10^{-10}$ in unit coordinates) or
     * -1. On the common boundary of several cut cells, the cell with the origin
     * @p preferred_origin is preferred (tolerance $10^{-10}$ @p cell_size).
     */
    int
    locate(const dealii::Point<dim> &x,
           const dealii::Point<dim> &preferred_origin,
           const double              cell_size) const;

    /**
     * @brief Data of the gathered cut cells.
     */
    const std::vector<CutCellData> &
    get_cut_cells() const;

    /**
     * @brief Polynomial basis of the cut cells.
     */
    const NarrowBand::internal::TensorProductBasis<dim> &
    get_basis() const;

  private:
    using BoxTree = decltype(dealii::pack_rtree(
      std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>>()));
    using PointTree =
      decltype(dealii::pack_rtree(std::vector<std::pair<dealii::Point<dim>, unsigned int>>()));

    /// Polynomial basis of the cut cells.
    std::unique_ptr<NarrowBand::internal::TensorProductBasis<dim>> basis;

    /// Gathered cut cells.
    std::vector<CutCellData> cut_cells;

    /// Bounding boxes of the cut cells (slightly enlarged).
    std::vector<std::pair<dealii::BoundingBox<dim>, unsigned int>> boxes;

    /// R-trees of the bounding boxes and of the quadrature points of the interface.
    BoxTree   box_tree;
    PointTree point_tree;

    /// Whether the cut cells of this process or any process contain interface points.
    bool local_interface  = false;
    bool global_interface = false;
  };
} // namespace MeltPoolDG::LevelSet

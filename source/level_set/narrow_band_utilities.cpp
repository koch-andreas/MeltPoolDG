#include <deal.II/base/exceptions.h>
#include <deal.II/base/geometry_info.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/polynomial.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria_base.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/grid/grid_tools.h>

#include <deal.II/hp/fe_values.h>
#include <deal.II/hp/mapping_collection.h>
#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/full_matrix.h>

#include <deal.II/non_matching/quadrature_generator.h>

#include <meltpooldg/level_set/narrow_band_closest_point_tools.hpp>
#include <meltpooldg/level_set/narrow_band_utilities.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <optional>

namespace MeltPoolDG::LevelSet::NarrowBand
{
  template <int dim>
  dealii::hp::FECollection<dim>
  create_layered_band_fe_collection(const unsigned int fe_degree)
  {
    dealii::hp::FECollection<dim> fe_collection;
    fe_collection.push_back(dealii::FE_Nothing<dim>());      // inactive
    fe_collection.push_back(dealii::FE_DGQ<dim>(fe_degree)); // cut
    fe_collection.push_back(dealii::FE_DGQ<dim>(fe_degree)); // first layer
    fe_collection.push_back(dealii::FE_DGQ<dim>(fe_degree)); // outer layers
    return fe_collection;
  }

  template <int dim>
  dealii::hp::FECollection<dim>
  create_layered_cut_fe_collection(const unsigned int fe_degree)
  {
    dealii::hp::FECollection<dim> fe_collection;
    fe_collection.push_back(dealii::FE_Nothing<dim>());      // inactive
    fe_collection.push_back(dealii::FE_DGQ<dim>(fe_degree)); // cut
    fe_collection.push_back(dealii::FE_Nothing<dim>());      // first layer
    fe_collection.push_back(dealii::FE_Nothing<dim>());      // outer layers
    return fe_collection;
  }

  template <int dim, typename number>
  void
  interpolate_to_continuous_field(
    const dealii::DoFHandler<dim>                            &dof_handler_band,
    const dealii::LinearAlgebra::distributed::Vector<number> &band_field,
    const dealii::DoFHandler<dim>                            &dof_handler,
    const CellFunction<dim, number>                          &outside_value,
    dealii::LinearAlgebra::distributed::Vector<number>       &field)
  {
    using VectorType = dealii::LinearAlgebra::distributed::Vector<number>;

    AssertThrow(&dof_handler_band.get_triangulation() == &dof_handler.get_triangulation(),
                dealii::ExcMessage("The DoFHandlers must share the triangulation."));
    AssertThrow(not dof_handler.has_hp_capabilities() and dof_handler.get_fe().has_support_points(),
                dealii::ExcMessage("The target DoFHandler must have one FE with support points."));

    const auto &fe             = dof_handler.get_fe();
    const auto &support_points = fe.get_unit_support_points();

    band_field.update_ghost_values();

    // sums and counts of the values of the cells in the band and of the other cells
    VectorType band_sum, band_count, outside_sum, outside_count;
    for (auto *vector : {&band_sum, &band_count, &outside_sum, &outside_count})
      vector->reinit(field);
    field.zero_out_ghost_values();

    std::vector<dealii::types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
    dealii::Vector<number>                       band_values;

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned())
          continue;

        cell->get_dof_indices(dof_indices);

        const auto  cell_band = cell->as_dof_handler_iterator(dof_handler_band);
        const auto &fe_band   = cell_band->get_fe();
        if (fe_band.n_dofs_per_cell() > 0)
          {
            band_values.reinit(fe_band.n_dofs_per_cell());
            cell_band->get_dof_values(band_field, band_values);
            for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
              {
                number value = 0.;
                for (unsigned int j = 0; j < fe_band.n_dofs_per_cell(); ++j)
                  value += band_values[j] * fe_band.shape_value(j, support_points[i]);
                band_sum(dof_indices[i]) += value;
                band_count(dof_indices[i]) += 1.;
              }
          }
        else
          {
            const number value = outside_value(cell);
            for (const auto index : dof_indices)
              {
                outside_sum(index) += value;
                outside_count(index) += 1.;
              }
          }
      }

    for (auto *vector : {&band_sum, &band_count, &outside_sum, &outside_count})
      vector->compress(dealii::VectorOperation::add);

    for (unsigned int i = 0; i < field.locally_owned_size(); ++i)
      {
        if (band_count.local_element(i) > 0.)
          field.local_element(i) = band_sum.local_element(i) / band_count.local_element(i);
        else if (outside_count.local_element(i) > 0.)
          field.local_element(i) = outside_sum.local_element(i) / outside_count.local_element(i);
        else
          field.local_element(i) = 0.;
      }

    field.update_ghost_values();
  }

  template <int dim, typename number>
  std::vector<bool>
  compute_cut_cells(const dealii::DoFHandler<dim>                            &dof_handler,
                    const dealii::LinearAlgebra::distributed::Vector<number> &level_set,
                    const unsigned int                                        fe_degree)
  {
    std::vector<bool> is_cut_cell(dof_handler.get_triangulation().n_active_cells(), false);

    const bool update_ghosts = not level_set.has_ghost_elements();
    if (update_ghosts)
      level_set.update_ghost_values();

    const dealii::hp::QCollection<1> q_collection(dealii::QGauss<1>(fe_degree + 1));

    dealii::NonMatching::DiscreteQuadratureGenerator<dim> quadrature_generator(q_collection,
                                                                               dof_handler,
                                                                               level_set);

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        quadrature_generator.generate(cell);
        is_cut_cell[cell->active_cell_index()] =
          quadrature_generator.get_surface_quadrature().size() > 0;
      }

    if (update_ghosts)
      level_set.zero_out_ghost_values();

    return is_cut_cell;
  }

  template <int dim>
  std::vector<unsigned int>
  compute_layers(const dealii::Triangulation<dim> &triangulation,
                 const std::vector<bool>          &is_cut_cell,
                 const unsigned int                n_layers)
  {
    AssertDimension(is_cut_cell.size(), triangulation.n_active_cells());

    constexpr unsigned int    invalid = dealii::numbers::invalid_unsigned_int;
    std::vector<unsigned int> layers(triangulation.n_active_cells(), invalid);

    const bool is_parallel =
      dynamic_cast<const dealii::parallel::TriangulationBase<dim> *>(&triangulation) != nullptr;

    // communicate the layers of the locally owned cells to the ghost cells
    const auto exchange = [&]() {
      if (not is_parallel)
        return;

      dealii::GridTools::exchange_cell_data_to_ghosts<unsigned int, dealii::Triangulation<dim>>(
        triangulation,
        [&](const typename dealii::Triangulation<dim>::active_cell_iterator &cell)
          -> std::optional<unsigned int> { return layers[cell->active_cell_index()]; },
        [&](const typename dealii::Triangulation<dim>::active_cell_iterator &cell,
            const unsigned int &layer) { layers[cell->active_cell_index()] = layer; });
    };

    // cells sharing a vertex (locally owned and ghost cells)
    std::vector<std::vector<unsigned int>> vertex_to_cells(triangulation.n_vertices());
    for (const auto &cell : triangulation.active_cell_iterators())
      if (not cell->is_artificial())
        for (const unsigned int v : cell->vertex_indices())
          vertex_to_cells[cell->vertex_index(v)].push_back(cell->active_cell_index());

    for (const auto &cell : triangulation.active_cell_iterators())
      if (cell->is_locally_owned() and is_cut_cell[cell->active_cell_index()])
        layers[cell->active_cell_index()] = 0;
    exchange();

    for (unsigned int layer = 1; layer <= n_layers; ++layer)
      {
        for (const auto &cell : triangulation.active_cell_iterators())
          {
            if (not cell->is_locally_owned() or layers[cell->active_cell_index()] != invalid)
              continue;

            bool is_in_layer = false;
            for (const unsigned int v : cell->vertex_indices())
              for (const unsigned int other : vertex_to_cells[cell->vertex_index(v)])
                if (layers[other] == layer - 1)
                  is_in_layer = true;

            if (is_in_layer)
              layers[cell->active_cell_index()] = layer;
          }
        exchange();
      }

    return layers;
  }

  template <int dim>
  std::vector<unsigned int>
  distribute_dofs_layered(const std::vector<bool>             &is_cut_cell,
                          const unsigned int                   n_layers,
                          dealii::DoFHandler<dim>             &dof_handler_cut,
                          const dealii::hp::FECollection<dim> &fe_collection_cut,
                          dealii::DoFHandler<dim>             &dof_handler_band,
                          const dealii::hp::FECollection<dim> &fe_collection_band)
  {
    AssertThrow(n_layers >= 1, dealii::ExcMessage("The layered band requires at least one layer."));
    AssertThrow(fe_collection_cut.size() == 4 and fe_collection_band.size() == 4,
                dealii::ExcMessage("The layered band requires the layered FE collections."));
    AssertThrow(not dof_handler_cut.get_triangulation().has_hanging_nodes(),
                dealii::ExcMessage("The narrow-band level set does not support hanging nodes."));

    const std::vector<unsigned int> layers =
      compute_layers(dof_handler_cut.get_triangulation(), is_cut_cell, n_layers);

    for (auto *dof_handler : {&dof_handler_cut, &dof_handler_band})
      for (const auto &cell : dof_handler->active_cell_iterators())
        if (cell->is_locally_owned())
          {
            const unsigned int layer = layers[cell->active_cell_index()];
            cell->set_active_fe_index(layer == dealii::numbers::invalid_unsigned_int ?
                                        ActiveFEIndex::inactive :
                                      layer == 0 ? ActiveFEIndex::cut :
                                      layer == 1 ? ActiveFEIndex::neighbor :
                                                   ActiveFEIndex::outer);
          }

    dof_handler_cut.distribute_dofs(fe_collection_cut);
    dof_handler_band.distribute_dofs(fe_collection_band);

    return layers;
  }

  template <int dim, typename number>
  std::vector<dealii::Vector<number>>
  extract_cell_values(const dealii::DoFHandler<dim>                            &dof_handler,
                      const dealii::LinearAlgebra::distributed::Vector<number> &vector,
                      const std::vector<bool>                                  &cell_flags)
  {
    AssertDimension(cell_flags.size(), dof_handler.get_triangulation().n_active_cells());

    std::vector<dealii::Vector<number>> cell_values(cell_flags.size());

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or not cell_flags[cell->active_cell_index()])
          continue;

        auto &values = cell_values[cell->active_cell_index()];
        values.reinit(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_values(vector, values);
      }

    return cell_values;
  }

  template <int dim, typename number>
  void
  set_cell_values(const dealii::DoFHandler<dim>                      &dof_handler,
                  const std::vector<dealii::Vector<number>>          &cell_values,
                  dealii::LinearAlgebra::distributed::Vector<number> &vector)
  {
    AssertDimension(cell_values.size(), dof_handler.get_triangulation().n_active_cells());

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        const auto &values = cell_values[cell->active_cell_index()];
        if (values.size() == 0)
          continue;

        AssertDimension(values.size(), cell->get_fe().n_dofs_per_cell());
        cell->set_dof_values(values, vector);
      }
  }

  template <int dim, typename number>
  void
  copy_cut_cell_values(const dealii::DoFHandler<dim>                            &dof_handler_src,
                       const dealii::LinearAlgebra::distributed::Vector<number> &src,
                       const dealii::DoFHandler<dim>                            &dof_handler_dst,
                       dealii::LinearAlgebra::distributed::Vector<number>       &dst)
  {
    dealii::Vector<number> values;

    for (const auto &cell : dof_handler_src.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->active_fe_index() != ActiveFEIndex::cut)
          continue;

        const auto cell_dst = cell->as_dof_handler_iterator(dof_handler_dst);
        AssertThrow(cell_dst->active_fe_index() == ActiveFEIndex::cut,
                    dealii::ExcMessage("The cut cells of both DoFHandlers do not coincide."));
        AssertDimension(cell->get_fe().n_dofs_per_cell(), cell_dst->get_fe().n_dofs_per_cell());

        values.reinit(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_values(src, values);
        cell_dst->set_dof_values(values, dst);
      }
  }

  template <int dim, typename number>
  void
  copy_common_cell_values(const dealii::DoFHandler<dim>                            &dof_handler_src,
                          const dealii::LinearAlgebra::distributed::Vector<number> &src,
                          const dealii::DoFHandler<dim>                            &dof_handler_dst,
                          dealii::LinearAlgebra::distributed::Vector<number>       &dst)
  {
    dealii::Vector<number> values;

    for (const auto &cell : dof_handler_src.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        const auto cell_dst = cell->as_dof_handler_iterator(dof_handler_dst);
        if (cell_dst->get_fe().n_dofs_per_cell() == 0)
          continue;

        AssertDimension(cell->get_fe().n_dofs_per_cell(), cell_dst->get_fe().n_dofs_per_cell());

        values.reinit(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_values(src, values);
        cell_dst->set_dof_values(values, dst);
      }
  }

  template <int dim, typename number>
  number
  compute_eikonal_error(const dealii::Mapping<dim>                               &mapping,
                        const dealii::DoFHandler<dim>                            &dof_handler,
                        const dealii::LinearAlgebra::distributed::Vector<number> &level_set)
  {
    const bool update_ghosts = not level_set.has_ghost_elements();
    if (update_ghosts)
      level_set.update_ghost_values();

    const auto                  &fe_collection = dof_handler.get_fe_collection();
    dealii::hp::QCollection<dim> q_collection;
    for (unsigned int i = 0; i < fe_collection.size(); ++i)
      q_collection.push_back(dealii::QGauss<dim>(fe_collection[i].degree + 1));

    // Note: hp::FEValues keeps pointers to the collections; thus, they must outlive it.
    const dealii::hp::MappingCollection<dim> mapping_collection(mapping);
    dealii::hp::FEValues<dim>                hp_fe_values(mapping_collection,
                                           fe_collection,
                                           q_collection,
                                           dealii::update_gradients | dealii::update_JxW_values);

    std::vector<dealii::Tensor<1, dim, number>> gradients;

    number error = 0., volume = 0.;
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->active_fe_index() != ActiveFEIndex::cut or
            cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        hp_fe_values.reinit(cell);
        const auto &fe_values = hp_fe_values.get_present_fe_values();

        gradients.resize(fe_values.n_quadrature_points);
        fe_values.get_function_gradients(level_set, gradients);

        for (const unsigned int q : fe_values.quadrature_point_indices())
          {
            error +=
              dealii::Utilities::fixed_power<2>(gradients[q].norm() - 1.0) * fe_values.JxW(q);
            volume += fe_values.JxW(q);
          }
      }

    if (update_ghosts)
      level_set.zero_out_ghost_values();

    const auto mpi_comm = dof_handler.get_mpi_communicator();
    error               = dealii::Utilities::MPI::sum(error, mpi_comm);
    volume              = dealii::Utilities::MPI::sum(volume, mpi_comm);

    return volume > 0. ? std::sqrt(error / volume) : 0.;
  }

  template <int dim, typename number>
  std::pair<unsigned int, unsigned int>
  count_new_cut_cells(const dealii::Mapping<dim>                               &mapping,
                      const dealii::DoFHandler<dim>                            &dof_handler,
                      const dealii::LinearAlgebra::distributed::Vector<number> &level_set,
                      const std::vector<bool>                                  &is_cut_cell)
  {
    AssertDimension(is_cut_cell.size(), dof_handler.get_triangulation().n_active_cells());

    const auto &fe = dof_handler.get_fe_collection()[ActiveFEIndex::cut];

    const dealii::Quadrature<dim - 1> face_quadrature = [&]() -> dealii::Quadrature<dim - 1> {
      if constexpr (dim == 1)
        return dealii::QGauss<0>(1);
      else
        return dealii::QGaussLobatto<dim - 1>(fe.degree + 2);
    }();
    dealii::FEFaceValues<dim> fe_face_values(mapping, fe, face_quadrature, dealii::update_values);
    std::vector<number>       values(face_quadrature.size());

    unsigned int n_new_cut_cells = 0, n_unconnected_cut_cells = 0;

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or not is_cut_cell[cell->active_cell_index()] or
            cell->active_fe_index() == ActiveFEIndex::cut or cell->get_fe().n_dofs_per_cell() == 0)
          continue;

        ++n_new_cut_cells;

        bool is_connected = false;
        for (const unsigned int f : cell->face_indices())
          {
            if (cell->at_boundary(f) or cell->neighbor(f)->active_fe_index() != ActiveFEIndex::cut)
              continue;

            fe_face_values.reinit(cell, f);
            fe_face_values.get_function_values(level_set, values);
            if (*std::min_element(values.begin(), values.end()) <= 0. and
                *std::max_element(values.begin(), values.end()) >= 0.)
              is_connected = true;
          }

        if (not is_connected)
          ++n_unconnected_cut_cells;
      }

    const MPI_Comm comm = dof_handler.get_mpi_communicator();
    return {dealii::Utilities::MPI::sum(n_new_cut_cells, comm),
            dealii::Utilities::MPI::sum(n_unconnected_cut_cells, comm)};
  }

  namespace
  {
    /**
     * Binomial coefficient.
     */
    inline double
    binomial(const unsigned int n, const unsigned int k)
    {
      double value = 1.;
      for (unsigned int i = 1; i <= k; ++i)
        value = value * (n - k + i) / i;
      return value;
    }

    /**
     * Subdivision of the tensor-product Bernstein polynomial of degree @p p in @p n_directions
     * variables with the coefficients @p coefficients at the midpoints in all directions (de
     * Casteljau algorithm): coefficients of the 2^n_directions children.
     */
    std::vector<std::vector<double>>
    bernstein_subdivide(const std::vector<double> &coefficients,
                        const unsigned int         p,
                        const unsigned int         n_directions)
    {
      std::vector<std::vector<double>> patches{coefficients};
      std::vector<double>              line(p + 1), left(p + 1), right(p + 1);
      for (unsigned int e = 0, stride = 1; e < n_directions; ++e, stride *= p + 1)
        {
          std::vector<std::vector<double>> split;
          for (const auto &patch : patches)
            {
              std::vector<double> lower(patch.size()), higher(patch.size());
              for (unsigned int start = 0; start < patch.size(); ++start)
                {
                  // first index of a line in direction e
                  if ((start / stride) % (p + 1) != 0)
                    continue;
                  for (unsigned int i = 0; i <= p; ++i)
                    line[i] = patch[start + i * stride];
                  left[0]  = line[0];
                  right[p] = line[p];
                  for (unsigned int r = 1; r <= p; ++r)
                    {
                      for (unsigned int i = 0; i + r <= p; ++i)
                        line[i] = 0.5 * (line[i] + line[i + 1]);
                      left[r]      = line[0];
                      right[p - r] = line[p - r];
                    }
                  for (unsigned int i = 0; i <= p; ++i)
                    {
                      lower[start + i * stride]  = left[i];
                      higher[start + i * stride] = right[i];
                    }
                }
              split.push_back(std::move(lower));
              split.push_back(std::move(higher));
            }
          patches = std::move(split);
        }

      // children in the order of their lower bounds (the most promising first)
      std::sort(patches.begin(), patches.end(), [](const auto &a, const auto &b) {
        return *std::min_element(a.begin(), a.end()) < *std::min_element(b.begin(), b.end());
      });
      return patches;
    }

    /**
     * Smallest corner coefficient (value of the polynomial at a corner of the patch).
     */
    double
    bernstein_corner_minimum(const std::vector<double> &coefficients,
                             const unsigned int         p,
                             const unsigned int         n_directions)
    {
      double value = std::numeric_limits<double>::infinity();
      for (unsigned int corner = 0; corner < (1u << n_directions); ++corner)
        {
          unsigned int index = 0;
          for (unsigned int e = 0, stride = 1; e < n_directions; ++e, stride *= p + 1)
            if (corner & (1u << e))
              index += p * stride;
          value = std::min(value, coefficients[index]);
        }
      return value;
    }

    /**
     * Recursion of bernstein_lower_bound(): updates @p bound with the lower bounds of the patches
     * of @p coefficients; returns true, if a nonpositive corner value has been found (stop).
     */
    bool
    bernstein_lower_bound_recursive(const std::vector<double> &coefficients,
                                    const unsigned int         p,
                                    const unsigned int         n_directions,
                                    const unsigned int         depth,
                                    const unsigned int         max_depth,
                                    double                    &bound)
    {
      // the children have coefficients, which are convex combinations of the coefficients of the
      // patch, i.e., their lower bounds are not smaller: a patch, whose bound is not below the
      // current one, does not change the result
      const double min_coefficient = *std::min_element(coefficients.begin(), coefficients.end());
      if (min_coefficient >= bound)
        return false;
      if (min_coefficient > 0. or depth == max_depth or n_directions == 0)
        {
          bound = min_coefficient;
          return false;
        }
      // the polynomial reaches zero (a corner value is a value of the polynomial)
      if (bernstein_corner_minimum(coefficients, p, n_directions) <= 0.)
        {
          bound = std::min(bound, min_coefficient);
          return true;
        }
      for (const auto &patch : bernstein_subdivide(coefficients, p, n_directions))
        if (bernstein_lower_bound_recursive(patch, p, n_directions, depth + 1, max_depth, bound))
          return true;
      return false;
    }
  } // namespace

  template <int dim>
  std::vector<BernsteinFaceData>
  create_bernstein_face_data(const dealii::FiniteElement<dim> &fe)
  {
    AssertThrow(fe.has_support_points(),
                dealii::ExcMessage("The Bernstein face data need an element with support points."));
    const unsigned int p              = fe.degree;
    const auto        &support_points = fe.get_unit_support_points();
    constexpr double   tolerance      = 1e-10;

    std::vector<BernsteinFaceData> face_data(2 * dim);
    for (unsigned int f = 0; f < 2 * dim; ++f)
      {
        const unsigned int direction = f / 2;
        const double       side      = f % 2;
        BernsteinFaceData &data      = face_data[f];

        // DoFs on the face and their face coordinates
        std::vector<std::vector<double>> coordinates;
        for (unsigned int i = 0; i < support_points.size(); ++i)
          if (std::abs(support_points[i][direction] - side) < tolerance)
            {
              data.dofs.push_back(i);
              std::vector<double> xi;
              for (unsigned int d = 0; d < dim; ++d)
                if (d != direction)
                  xi.push_back(support_points[i][d]);
              coordinates.push_back(xi);
            }
        const unsigned int n_face_dofs = data.dofs.size();
        AssertThrow(n_face_dofs == dealii::Utilities::pow(p + 1, dim - 1),
                    dealii::ExcMessage("The Bernstein face data need a tensor-product Lagrange "
                                       "element with (p+1)^(dim-1) support points on each face."));

        // matrix of the tensor-product Bernstein polynomials
        // B_k(xi) = prod_e binom(p, k_e) xi_e^k_e (1 - xi_e)^(p - k_e) at the face DoFs
        dealii::FullMatrix<double> bernstein(n_face_dofs, n_face_dofs);
        for (unsigned int j = 0; j < n_face_dofs; ++j)
          for (unsigned int k = 0; k < n_face_dofs; ++k)
            {
              double       value = 1.;
              unsigned int index = k;
              for (unsigned int e = 0; e + 1 < dim; ++e, index /= p + 1)
                {
                  const unsigned int k_e  = index % (p + 1);
                  const double       xi_e = coordinates[j][e];
                  value *= binomial(p, k_e) * std::pow(xi_e, k_e) * std::pow(1. - xi_e, p - k_e);
                }
              bernstein(j, k) = value;
            }
        data.bernstein_coefficients = bernstein;
        data.bernstein_coefficients.gauss_jordan();
      }

    return face_data;
  }

  double
  bernstein_minimum_bound(const std::vector<double> &coefficients,
                          const unsigned int         p,
                          const unsigned int         n_directions,
                          const unsigned int         depth,
                          const unsigned int         max_depth,
                          double                    &upper)
  {
    const double min_coefficient = *std::min_element(coefficients.begin(), coefficients.end());
    if (min_coefficient > 0. or min_coefficient >= upper)
      return std::numeric_limits<double>::infinity();

    // values at the corners of the patch (indices with k_e in {0, p} for all directions)
    upper = std::min(upper, bernstein_corner_minimum(coefficients, p, n_directions));

    if (depth == max_depth or n_directions == 0)
      return min_coefficient;

    double bound = std::numeric_limits<double>::infinity();
    for (const auto &patch : bernstein_subdivide(coefficients, p, n_directions))
      bound =
        std::min(bound,
                 bernstein_minimum_bound(patch, p, n_directions, depth + 1, max_depth, upper));
    return bound;
  }

  double
  bernstein_lower_bound(const std::vector<double> &coefficients,
                        const unsigned int         p,
                        const unsigned int         n_directions,
                        const unsigned int         max_depth)
  {
    double bound = std::numeric_limits<double>::infinity();
    bernstein_lower_bound_recursive(coefficients, p, n_directions, 0, max_depth, bound);
    return bound;
  }

  template <int dim, typename number>
  double
  compute_band_boundary_margin(const dealii::DoFHandler<dim> &dof_handler,
                               const dealii::LinearAlgebra::distributed::Vector<number> &level_set,
                               const std::vector<int>                                   &cell_signs)
  {
    AssertDimension(cell_signs.size(), dof_handler.get_triangulation().n_active_cells());

    const auto        &fe        = dof_handler.get_fe_collection()[ActiveFEIndex::cut];
    const unsigned int p         = fe.degree;
    const auto         face_data = create_bernstein_face_data<dim>(fe);

    // maximum depth of the subdivision: the error of the bound decreases with 4^-depth relative to
    // the variation of the coefficients on the face, i.e., a face, on which s phi is positive by
    // less than about 1e-6 h, counts as reached by the zero level set
    constexpr unsigned int max_depth = 10;

    const bool has_ghost_elements = level_set.has_ghost_elements();
    if (not has_ghost_elements)
      level_set.update_ghost_values();

    std::vector<dealii::types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
    dealii::Vector<double>                       face_values, coefficients;
    std::vector<double>                          signed_coefficients;
    double                                       margin = std::numeric_limits<double>::infinity();
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (not cell->is_locally_owned() or cell->get_fe().n_dofs_per_cell() == 0)
          continue;
        AssertDimension(cell->get_fe().n_dofs_per_cell(), fe.n_dofs_per_cell());

        bool has_dof_indices = false;
        for (const unsigned int f : cell->face_indices())
          {
            if (cell->at_boundary(f))
              continue;

            const auto neighbor = cell->neighbor(f);
            if (neighbor->has_children() or neighbor->get_fe().n_dofs_per_cell() > 0)
              continue;

            const int sign = cell_signs[neighbor->active_cell_index()];
            if (sign == 0)
              continue;

            if (not has_dof_indices)
              {
                cell->get_dof_indices(dof_indices);
                has_dof_indices = true;
              }

            const BernsteinFaceData &data = face_data[f];
            face_values.reinit(data.dofs.size());
            coefficients.reinit(data.dofs.size());
            for (unsigned int j = 0; j < data.dofs.size(); ++j)
              face_values[j] = level_set(dof_indices[data.dofs[j]]);
            data.bernstein_coefficients.vmult(coefficients, face_values);

            const double h = cell->minimum_vertex_distance();
            signed_coefficients.resize(coefficients.size());
            for (unsigned int k = 0; k < coefficients.size(); ++k)
              signed_coefficients[k] = sign * coefficients[k] / h;
            margin =
              std::min(margin, bernstein_lower_bound(signed_coefficients, p, dim - 1, max_depth));
          }
      }

    if (not has_ghost_elements)
      level_set.zero_out_ghost_values();

    return dealii::Utilities::MPI::min(margin, dof_handler.get_mpi_communicator());
  }

  template <int dim>
  ModalSmoothnessIndicator<dim>::ModalSmoothnessIndicator(const dealii::FiniteElement<dim> &fe)
  {
    const unsigned int p = fe.degree;
    AssertThrow(p >= 2 and fe.n_dofs_per_cell() == dealii::Utilities::pow(p + 1, dim),
                dealii::ExcMessage("The modal smoothness indicator requires a tensor-product "
                                   "element of degree p >= 2."));

    const unsigned int n_modes = dealii::Utilities::pow(p + 1, dim);

    // Legendre polynomials on the unit interval
    std::vector<dealii::Polynomials::Legendre> legendre;
    for (unsigned int k = 0; k <= p; ++k)
      legendre.emplace_back(k);

    // Gauss quadrature, which integrates the products of the Legendre modes and the shape
    // functions exactly
    const dealii::QGauss<dim> quadrature(p + 1);

    modal_projection.reinit(n_modes, fe.n_dofs_per_cell());
    mode_norms.assign(n_modes, 0.);
    is_highest_mode.assign(n_modes, false);

    for (unsigned int a = 0; a < n_modes; ++a)
      {
        // tensor index of the mode (the constant mode a = 0 first)
        std::array<unsigned int, dim> alpha;
        for (unsigned int d = 0, index = a; d < dim; ++d)
          {
            alpha[d] = index % (p + 1);
            index /= (p + 1);
            if (alpha[d] == p)
              is_highest_mode[a] = true;
          }

        for (unsigned int q = 0; q < quadrature.size(); ++q)
          {
            double mode = 1.;
            for (unsigned int d = 0; d < dim; ++d)
              mode *= legendre[alpha[d]].value(quadrature.point(q)[d]);

            mode_norms[a] += mode * mode * quadrature.weight(q);
            for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
              modal_projection(a, i) +=
                mode * fe.shape_value(i, quadrature.point(q)) * quadrature.weight(q);
          }

        for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
          modal_projection(a, i) /= mode_norms[a];
      }
  }

  template <int dim>
  unsigned int
  n_cells_with_active_fe_index(const dealii::DoFHandler<dim> &dof_handler,
                               const unsigned int             active_fe_index)
  {
    unsigned int n_cells = 0;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() and cell->active_fe_index() == active_fe_index)
        ++n_cells;

    return dealii::Utilities::MPI::sum(n_cells, dof_handler.get_mpi_communicator());
  }

  // explicit instantiations
#define MPDG_INSTANTIATE_NARROW_BAND_UTILITIES(dim)                                          \
  template dealii::hp::FECollection<dim> create_layered_band_fe_collection<dim>(             \
    const unsigned int);                                                                     \
  template dealii::hp::FECollection<dim> create_layered_cut_fe_collection<dim>(              \
    const unsigned int);                                                                     \
  template std::vector<unsigned int> compute_layers<dim>(const dealii::Triangulation<dim> &, \
                                                         const std::vector<bool> &,          \
                                                         const unsigned int);                \
  template std::vector<unsigned int> distribute_dofs_layered<dim>(                           \
    const std::vector<bool> &,                                                               \
    const unsigned int,                                                                      \
    dealii::DoFHandler<dim> &,                                                               \
    const dealii::hp::FECollection<dim> &,                                                   \
    dealii::DoFHandler<dim> &,                                                               \
    const dealii::hp::FECollection<dim> &);                                                  \
  template void interpolate_to_continuous_field<dim, double>(                                \
    const dealii::DoFHandler<dim> &,                                                         \
    const dealii::LinearAlgebra::distributed::Vector<double> &,                              \
    const dealii::DoFHandler<dim> &,                                                         \
    const CellFunction<dim, double> &,                                                       \
    dealii::LinearAlgebra::distributed::Vector<double> &);                                   \
  template void copy_common_cell_values<dim, double>(                                        \
    const dealii::DoFHandler<dim> &,                                                         \
    const dealii::LinearAlgebra::distributed::Vector<double> &,                              \
    const dealii::DoFHandler<dim> &,                                                         \
    dealii::LinearAlgebra::distributed::Vector<double> &);                                   \
  template std::vector<bool> compute_cut_cells<dim, double>(                                 \
    const dealii::DoFHandler<dim> &,                                                         \
    const dealii::LinearAlgebra::distributed::Vector<double> &,                              \
    const unsigned int);                                                                     \
  template std::vector<dealii::Vector<double>> extract_cell_values<dim, double>(             \
    const dealii::DoFHandler<dim> &,                                                         \
    const dealii::LinearAlgebra::distributed::Vector<double> &,                              \
    const std::vector<bool> &);                                                              \
  template void set_cell_values<dim, double>(                                                \
    const dealii::DoFHandler<dim> &,                                                         \
    const std::vector<dealii::Vector<double>> &,                                             \
    dealii::LinearAlgebra::distributed::Vector<double> &);                                   \
  template void copy_cut_cell_values<dim, double>(                                           \
    const dealii::DoFHandler<dim> &,                                                         \
    const dealii::LinearAlgebra::distributed::Vector<double> &,                              \
    const dealii::DoFHandler<dim> &,                                                         \
    dealii::LinearAlgebra::distributed::Vector<double> &);                                   \
  template double compute_eikonal_error<dim, double>(                                        \
    const dealii::Mapping<dim> &,                                                            \
    const dealii::DoFHandler<dim> &,                                                         \
    const dealii::LinearAlgebra::distributed::Vector<double> &);                             \
  template std::pair<unsigned int, unsigned int> count_new_cut_cells<dim, double>(           \
    const dealii::Mapping<dim> &,                                                            \
    const dealii::DoFHandler<dim> &,                                                         \
    const dealii::LinearAlgebra::distributed::Vector<double> &,                              \
    const std::vector<bool> &);                                                              \
  template double compute_band_boundary_margin<dim, double>(                                 \
    const dealii::DoFHandler<dim> &,                                                         \
    const dealii::LinearAlgebra::distributed::Vector<double> &,                              \
    const std::vector<int> &);                                                               \
  template std::vector<BernsteinFaceData> create_bernstein_face_data<dim>(                   \
    const dealii::FiniteElement<dim> &);                                                     \
  template unsigned int n_cells_with_active_fe_index<dim>(const dealii::DoFHandler<dim> &,   \
                                                          const unsigned int);

  MPDG_INSTANTIATE_NARROW_BAND_UTILITIES(1)
  MPDG_INSTANTIATE_NARROW_BAND_UTILITIES(2)
  MPDG_INSTANTIATE_NARROW_BAND_UTILITIES(3)

#undef MPDG_INSTANTIATE_NARROW_BAND_UTILITIES

  template class ModalSmoothnessIndicator<1>;
  template class ModalSmoothnessIndicator<2>;
  template class ModalSmoothnessIndicator<3>;
} // namespace MeltPoolDG::LevelSet::NarrowBand

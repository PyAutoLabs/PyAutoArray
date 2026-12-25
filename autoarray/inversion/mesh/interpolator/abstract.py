import numpy as np


class AbstractInterpolator:

    # Whether zero-weight mapping entries are excluded when counting the data points mapped to each pixel for
    # adaptive pixel signals (`mapper_util.adaptive_pixel_signals_from`). Only Delaunay tables set this: their
    # zero-weight entries are arbitrary duplicates from the triangle choice (PyAutoArray#627).
    exclude_zero_weight_mappings = False

    # The largest absolute weight treated as zero by `exclude_zero_weight_mappings`.
    zero_weight_tolerance = 0.0

    def __init__(
        self,
        mesh,
        mesh_grid,
        data_grid,
        adapt_data: np.ndarray = None,
        xp=np,
    ):
        self.mesh = mesh
        self.mesh_grid = mesh_grid
        self.data_grid = data_grid
        self.adapt_data = adapt_data
        self.use_jax = xp is not np

    @property
    def _xp(self):
        if self.use_jax:
            import jax.numpy as jnp

            return jnp
        return np

    @property
    def source_plane_mesh_grid(self):
        """
        The source-plane (y,x) position of every mesh pixel, in the order of the reconstruction. For most meshes
        this is the `mesh_grid` the interpolator was built from; the adaptive rectangular interpolator overrides it.
        """
        return self.mesh_grid

    @property
    def regularization_mesh_grid(self):
        """
        The (y,x) positions kernel regularizations measure pixel-to-pixel distances on. For most meshes these are
        the source-plane pixel positions. For the adaptive rectangular meshes they are the regular lattice
        `mesh_grid`, so distances are measured in the mesh's stretched (CDF) coordinates, see
        `InterpolatorRectangular.source_plane_mesh_grid`.
        """
        return self.mesh_grid

    @property
    def _mappings_sizes_weights(self):
        raise NotImplementedError(
            "Subclasses of AbstractInterpolator must implement the _mappings_sizes_weights property."
        )

    @property
    def mappings(self):
        mappings, _, _ = self._mappings_sizes_weights
        return mappings

    @property
    def sizes(self):
        _, sizes, _ = self._mappings_sizes_weights
        return sizes

    @property
    def weights(self):
        _, _, weights = self._mappings_sizes_weights
        return weights

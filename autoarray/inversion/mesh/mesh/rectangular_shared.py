class RectangularSharedMesh:
    def __init__(self, interpolator):
        """
        The source-plane mesh of a rectangular pixelization built from a reference dataset, which other datasets map
        onto.

        A mesh of the Delaunay family is shared between datasets by giving each the same vertices. The pixels of a
        rectangular mesh depend on more than their centres: the reference dataset's traced grid sets their extent
        and, for the adaptive meshes, the transform which packs them together, and its adapt image can weight that
        transform. This object holds the reference dataset's interpolator, which has all of these.

        It is made by `AbstractMesh.shared_mesh_grid_from` and is given to other datasets as the
        `source_plane_mesh_grid` of `AbstractMesh.interpolator_from`, with `relocate_mesh_grid=False`.

        Parameters
        ----------
        interpolator
            The rectangular interpolator of the reference dataset.
        """
        self.interpolator = interpolator

    @property
    def array(self):
        """
        The source-plane (y,x) centre of every mesh pixel.
        """
        return self.interpolator.source_plane_mesh_grid.array

from .mesh import TriMesh, boundary_corner_indices
from .fem import CrossFieldFEM
from .solver import solve_cross_field, CrossFieldResult
from .singularities import find_singularities, all_singularities, triangle_cross_vectors
from . import compare
from .geometry import triangulate_polygon, load_mesh, circle_loop, rectangle_loop

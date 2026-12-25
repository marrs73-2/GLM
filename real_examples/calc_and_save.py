from unittest import result

from crossfield.auxilaries import load_mesh, get_triangulation
from crossfield.auxilaries import get_triangulation
from crossfield import (TriMesh, solve_cross_field, find_singularities, all_singularities)
from crossfield.new_viz import view_singularities, singularity_edge_positions, view_crossfield, edge_cross_vectors, view_field
from crossfield.singularities import all_singularities, triangle_cross_vectors
import gmsh
import sys
from crossfield.auxilaries import Timer, save_result

filename = sys.argv[1] if len(sys.argv) > 1 else "3D_blocks"
eps_arg = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
# Получение данных о начальной триангуляции из готовой модели gmsh
load_mesh(f"real_examples/models/{filename}.msh", name="imported")

# визуализация сетки сразу для отладки
# gmsh.fltk.run()
# gmsh.finalize()

V, F = get_triangulation()

# Расчёт поля крестов и сингулярностей
mesh = TriMesh.from_arrays(V, F)

with Timer("cross field calculation"):
    result = solve_cross_field(mesh, eps=eps_arg)

print("GLM: started calculating singularities")
mesh = result.fem.mesh

with Timer("singularities calculation"):
    s = all_singularities(result)

print("GLM: saving calculated data")
save_result(f"real_examples/npz_saves/{filename}_{eps_arg}.npz", result, s, sing_pos=None)


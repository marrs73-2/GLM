import gmsh
import math
import sys
import os

from MyGmshLib import createPolygon
from crossfield import (TriMesh, solve_cross_field, find_singularities, all_singularities,
                        triangulate_polygon, circle_loop, rectangle_loop)

import numpy as np


gmsh.initialize()

def createGeometryAndMesh():
    gmsh.model.add("SecondDetail")

    gmsh.model.occ.addBox(0, 0, 0, 36, 38, 48, tag=1)
    gmsh.model.occ.addBox(21, 0, 15, 15, 30, 33, tag=2)

    cut_1 = gmsh.model.occ.cut([(3, 1)], [(3, 2)], tag=3, removeObject=True,  removeTool=True)

    wedge_tag = gmsh.model.occ.addWedge(0, 0, 48, 21, 23, 23)
    gmsh.model.occ.rotate([(3, wedge_tag)], 0, 38, 48,  0, 1, 0, math.pi/2) 
    cut_2 = gmsh.model.occ.cut([(3, 3)], [(3, wedge_tag)], tag=1,removeObject=True,  removeTool=True)

    triangle_tag = createPolygon([[11, 23, 25], [11, 8, 25], [11, 8, 48], [11, 23, 48]])
    wedge_two = gmsh.model.occ.extrude([(2, triangle_tag)], 10, 0, 0)

    wedge_two_tag = next(tag for dim, tag in wedge_two if dim == 3)
    cut_3 = gmsh.model.occ.cut([(3, 1)], [(3, wedge_two_tag)], tag=200,removeObject=True,  removeTool=True)
    # булевы операции возвращают лишь тег объекта наивысшей размености

    gmsh.model.occ.synchronize()

    return cut_3

cut_out = createGeometryAndMesh()

gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 1.0)

gmsh.model.mesh.generate(2)

from crossfield.auxilaries import get_triangulation
V, F = get_triangulation()

mesh = TriMesh.from_arrays(V, F)
result = solve_cross_field(mesh, eps=0.1)
s = find_singularities(result)


import numpy as np
import pyvista as pv

def to_polydata(V, F):
    # VTK ждёт формат [n, i0, i1, i2, n, j0, j1, j2, ...]
    faces = np.column_stack([np.full(len(F), 3, dtype=np.int64), F]).ravel()
    return pv.PolyData(np.asarray(V, dtype=np.float64), faces)
    # в свежих версиях есть просто: pv.PolyData.from_regular_faces(V, F)

# mesh = to_polydata(V, F)
# mesh.plot(show_edges=True, color="lightgray", line_width=1)

from crossfield.singularities import all_singularities, triangle_cross_vectors
from crossfield.new_viz import view_singularities

print(type(result), id(result))   # строка 66
mesh = result.fem.mesh
s = all_singularities(result)

# только сингулярности
p = view_singularities(mesh.V, mesh.F, s, show_triangles=True)

# вместе с кроссами на каждом треугольнике
p = view_singularities(mesh.V, mesh.F, s,
                       crosses=(mesh.triangle_centroids(),
                                *triangle_cross_vectors(result)[:2]))

# только interior, без углов границы
p = view_singularities(mesh.V, mesh.F, s.interior)

# сетка без ничего
p = view_singularities(mesh.V, mesh.F)


import gmsh
import math
import sys
import os

from MyGmshLib import createPolygon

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

result = createGeometryAndMesh()

gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.5)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 1.0) # влияет именно эта характеристика в основном на кол-во элементов

gmsh.model.mesh.generate(2)
if os.path.basename(os.getcwd()) == "diploma":
    gmsh.write("real_examples/models/3D_blocks_fine.msh")
else:
    gmsh.write("3D_blocks_fine.msh")
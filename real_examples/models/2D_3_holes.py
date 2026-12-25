import gmsh
import math
import sys
import os

from real_examples.models.MyGmshLib import createPolygon

gmsh.initialize()

def createGeometryAndMesh():
    factory = gmsh.model.occ
    gmsh.model.add("SecondDetail")

    factory.addDisk(5, 5, 0, 10, 10, tag=1)
    factory.addDisk(-6, -6, 0, 10, 10, tag=2)
    factory.addDisk(6, -6, 0, 10, 10, tag=3)

    factory.fuse([(2, 1)], [(2, 2), (2, 3)], tag=4, removeObject=True, removeTool=True)

    factory.addDisk(2, 3, 0, 2, 2, tag=5)
    factory.addDisk(-7, -7, 0, 3, 2, tag=6)
    factory.addDisk(4, -6, 0, 3, 3, tag=7)

    cut_1 = gmsh.model.occ.cut([(2, 4)], [(2, 5)], removeObject=True,  removeTool=True)
    #print(f"cut_1 = {cut_1}") ## cut_1 = ([(2, 4)], [[(2, 4)], []])
    cut_2 = gmsh.model.occ.cut([(2, cut_1[0][0][1])], [(2, 6)], removeObject=True,  removeTool=True)
    cut_3 = gmsh.model.occ.cut([(2, cut_2[0][0][1])], [(2, 7)], removeObject=True,  removeTool=True)

    gmsh.model.occ.synchronize()

result = createGeometryAndMesh()

gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.3)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.6) # влияет именно эта характеристика в основном на кол-во элементов

gmsh.model.mesh.generate(2)
if os.path.basename(os.getcwd()) == "diploma":
    gmsh.write("real_examples/models/2D_3_holes.msh")
else:
    gmsh.write("2D_3_holes.msh")

gmsh.fltk.run()
gmsh.finalize()
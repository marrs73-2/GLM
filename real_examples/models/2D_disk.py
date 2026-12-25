import gmsh
import math
import sys
import os

from real_examples.models.MyGmshLib import createPolygon

gmsh.initialize()

def createGeometryAndMesh():
    gmsh.model.add("SecondDetail")

    gmsh.model.occ.addDisk(0, 0, 0, 10, 10, tag=1)
    gmsh.model.occ.synchronize()

result = createGeometryAndMesh()

gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.3)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.6) # влияет именно эта характеристика в основном на кол-во элементов

gmsh.model.mesh.generate(2)
if os.path.basename(os.getcwd()) == "diploma":
    gmsh.write("real_examples/models/2D_disk.msh")
else:
    gmsh.write("2D_disk.msh")

gmsh.fltk.run()
gmsh.finalize()
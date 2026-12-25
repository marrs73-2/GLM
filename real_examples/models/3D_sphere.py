import gmsh
import math
import sys
import os

from real_examples.models.MyGmshLib import createPolygon

gmsh.initialize()

def createGeometryAndMesh():
    gmsh.model.add("SecondDetail")

    gmsh.model.occ.addSphere(0, 0, 0, 6, tag=1)
    gmsh.model.occ.synchronize()

result = createGeometryAndMesh()

gmsh.option.setNumber("Mesh.Algorithm", 1)
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.3)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.6) # влияет именно эта характеристика в основном на кол-во элементов
gmsh.option.setNumber("Mesh.Smoothing", 100)      # больше шагов сглаживания
gmsh.option.setNumber("Mesh.Optimize", 1)        # явно включаем оптимизацию (и так 1 по умолчанию)
gmsh.option.setNumber("Mesh.OptimizeThreshold", 0.3) # оптимизировать элементы с качеством ниже порога


gmsh.model.mesh.generate(2)
if os.path.basename(os.getcwd()) == "diploma":
    gmsh.write("real_examples/models/3D_sphere.msh")
else:
    gmsh.write("3D_sphere.msh")

gmsh.fltk.run()
gmsh.finalize()
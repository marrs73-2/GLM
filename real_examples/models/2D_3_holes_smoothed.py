import gmsh
import math
import sys
import os

from real_examples.models.MyGmshLib import createPolygon
import numpy as np

gmsh.initialize()

def get_circle_point(center, r, base_point, acc=0.3):
    """
    find a point on the circle closest to the given base_point
    """
    angles = np.linspace(0, 2 * np.pi, 100)
    points = np.array(center) + r * np.array([np.cos(angles), np.sin(angles)]).T

    for p in points:
        if np.linalg.norm(p - base_point) < acc:
            return list(p)
        
    return Exception("No point found on the circle within the given accuracy.")
    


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

    # начало сглаживания
    smooth_point1_arc_1 = get_circle_point(center=(5, 5), r=10, base_point=(-4.7, 7.2)) + [0]
    smooth_point1_arc_2 = get_circle_point(center=(-6, -6), r=10, base_point=(-8, 3.7), acc=0.5) + [0]
    smooth_tag1_arc_1 = factory.addPoint(*smooth_point1_arc_1)
    smooth_tag1_arc_2 = factory.addPoint(*smooth_point1_arc_2)
    smooth_tag1_middlepoint= factory.addPoint(-6, 5.1, 0)

    arc1 = factory.addCircleArc(smooth_tag1_arc_1, smooth_tag1_middlepoint, smooth_tag1_arc_2, center=False)
    smooth_tag1_inner_1 = factory.addPoint(-5.0, 2.0, 0)
    smooth_tag1_inner_2 = factory.addPoint(-3.2, 4.8, 0)
    inner_line1 = factory.addLine(smooth_tag1_inner_2, smooth_tag1_arc_1)
    inner_line2 = factory.addLine(smooth_tag1_inner_1, smooth_tag1_inner_2)
    inner_line3 = factory.addLine(smooth_tag1_arc_2, smooth_tag1_inner_1)
    loop1 = factory.addCurveLoop([arc1, inner_line1, inner_line2, inner_line3])
    surf1 = factory.addPlaneSurface([loop1])

    fuse_2 = factory.fuse([(2, cut_3[0][0][1])], [(2, surf1)], removeObject=True, removeTool=True)
    
    
    smooth_point2_arc_1 = get_circle_point(center=(6, -6), r=10, base_point=(3, -15.4)) + [0]
    smooth_point2_arc_2 = get_circle_point(center=(-6, -6), r=10, base_point=(-2.6, -15.3), acc=0.5) + [0]
    smooth_tag2_arc_1 = factory.addPoint(*smooth_point2_arc_1)
    smooth_tag2_arc_2 = factory.addPoint(*smooth_point2_arc_2)
    smooth_tag2_middlepoint= factory.addPoint(0, -14.7, 0)

    arc2 = factory.addCircleArc(smooth_tag2_arc_1, smooth_tag2_middlepoint, smooth_tag2_arc_2, center=False)
    smooth_tag2_inner_1 = factory.addPoint(-3.6, -11.20, 0)
    smooth_tag2_inner_2 = factory.addPoint(4, -11, 0)
    inner2_line1 = factory.addLine(smooth_tag2_inner_1, smooth_tag2_arc_2)
    inner2_line2 = factory.addLine(smooth_tag2_inner_1, smooth_tag2_inner_2)
    inner2_line3 = factory.addLine(smooth_tag2_arc_1, smooth_tag2_inner_2)
    loop2 = factory.addCurveLoop([arc2, inner2_line1, inner2_line2, inner2_line3])
    surf2 = factory.addPlaneSurface([loop2])

    fuse_3 = factory.fuse([(2, fuse_2[0][0][1])], [(2, surf2)], removeObject=True, removeTool=True)


    smooth_point3_arc_1 = get_circle_point(center=(5, 5), r=10, base_point=(14.8, 3.1)) + [0]
    smooth_point3_arc_2 = get_circle_point(center=(6, -6), r=10, base_point=(15.3, -2.3)) + [0]
    smooth_tag3_arc_1 = factory.addPoint(*smooth_point3_arc_1)
    smooth_tag3_arc_2 = factory.addPoint(*smooth_point3_arc_2)
    smooth_tag3_middlepoint= factory.addPoint(14.6, 0.3, 0)

    arc3 = factory.addCircleArc(smooth_tag3_arc_1, smooth_tag3_middlepoint, smooth_tag3_arc_2, center=False)
    smooth_tag3_inner_1 = factory.addPoint(12, 5, 0)
    smooth_tag3_inner_2 = factory.addPoint(11.2, -3, 0)
    inner3_line1 = factory.addLine(smooth_tag3_inner_1, smooth_tag3_arc_1)
    inner3_line2 = factory.addLine(smooth_tag3_inner_1, smooth_tag3_inner_2)
    inner3_line3 = factory.addLine(smooth_tag3_arc_2, smooth_tag3_inner_2)
    loop3 = factory.addCurveLoop([arc3, inner3_line1, inner3_line2, inner3_line3])
    surf3 = factory.addPlaneSurface([loop3])

    fuse_3 = factory.fuse([(2, fuse_3[0][0][1])], [(2, surf3)], removeObject=True, removeTool=True)

    gmsh.model.occ.synchronize()

result = createGeometryAndMesh()

gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.3)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.6) # влияет именно эта характеристика в основном на кол-во элементов

gmsh.model.mesh.generate(2)
if os.path.basename(os.getcwd()) == "diploma":
    gmsh.write("real_examples/models/2D_3_holes_smoothed.msh")
else:
    gmsh.write("2D_3_holes_smoothed.msh")

gmsh.fltk.run()
gmsh.finalize()
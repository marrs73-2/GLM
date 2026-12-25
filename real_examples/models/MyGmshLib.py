import gmsh
import math

def createPolygon(points):
    point_tags = []
    for point in points:
        point_tags.append(gmsh.model.occ.addPoint(point[0], point[1], point[2]))

    line_tags = []
    for i in range(len(point_tags)):
        first = point_tags[i]
        second = point_tags[(i + 1) % len(point_tags)]
        line_tags.append(gmsh.model.occ.addLine(first, second))

    curve_loop = gmsh.model.occ.addCurveLoop(line_tags)

    return gmsh.model.occ.addPlaneSurface([curve_loop])
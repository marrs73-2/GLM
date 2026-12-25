from unittest import result

from crossfield.auxilaries import load_mesh, get_triangulation
from crossfield.auxilaries import get_triangulation
from crossfield import (TriMesh, solve_cross_field, find_singularities, all_singularities)
from crossfield.new_viz import view_singularities, singularity_edge_positions, view_crossfield, edge_cross_vectors, view_field
from crossfield.singularities import all_singularities, triangle_cross_vectors
import gmsh
import sys

filename = sys.argv[1] if len(sys.argv) > 1 else "3D_blocks"

from crossfield.auxilaries import  load_result

print("GLM: Visualization started")
d, all_s = load_result(f"real_examples/npz_saves/{filename}.npz")


# view_field(d["V"], d["F"], all_s,
#            norm=d["norm_f"],
#            crosses=(d["e_mid"], d["e_pd1"], d["e_pd2"], 0.2 * d["e_len"]),
#            sing_pos=d["s_pos_edge"])



view_field(d["V"], d["F"], all_s,
           norm=d["norm_f"],
           crosses=(d["e_mid"], d["e_pd1"], d["e_pd2"], 0.2 * d["e_len"]),
           vectors_data=(d["e_mid"], d["e_dir"], d["e_norm"]),   # e_norm = |DOF|
           sing_pos=d["s_pos_edge"], vectors=True)
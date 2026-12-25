import numpy as np
import gmsh
import time

def get_triangulation(order: int = 1, compact: bool = True):
    """-> V (n,3) float64, F (m,3) int64 (0-based)"""

    print(f"GLM: converting gmsh mesh to integrated triangulation type")
    gmsh.model.mesh.generate(2)
    if order == 1:
        gmsh.model.mesh.setOrder(1)
    gmsh.model.mesh.removeDuplicateNodes()
    gmsh.model.mesh.removeDuplicateElements()

    # --- вершины ---
    tags, xyz, _ = gmsh.model.mesh.getNodes(
        dim=-1, tag=-1, includeBoundary=True, returnParametricCoord=False
    )
    tags = np.asarray(tags, dtype=np.int64)
    if tags.size == 0:                       # сетка не построилась вообще
        return np.empty((0, 3), np.float64), np.empty((0, 3), np.int64)
    V = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)

    lut = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    lut[tags] = np.arange(tags.size)

    # --- треугольники ---
    etypes, etags_list, enodes_list = gmsh.model.mesh.getElements(dim=2, tag=-1)
    faces = []
    for etype, etags, enodes in zip(etypes, etags_list, enodes_list):
        nnodes = gmsh.model.mesh.getElementProperties(etype)[3]
        conn = np.asarray(enodes, dtype=np.int64).reshape(-1, nnodes)
        if etype == 2:                       # Triangle 3
            faces.append(lut[conn])
        elif etype in (9, 20):               # Triangle 6 / 9 -> угловые первые три
            faces.append(lut[conn[:, :3]])
        elif etype == 3:                     # Quad 4
            raise ValueError("в сетке есть квады (Recombine?) — ожидалась триангуляция")

    F = np.concatenate(faces, axis=0) if faces else np.empty((0, 3), np.int64)
    assert (F >= 0).all(), "есть узлы, не попавшие в getNodes"

    if compact and F.size:                   # выкинуть неиспользуемые вершины
        used, inv = np.unique(F, return_inverse=True)
        V, F = V[used], inv.reshape(F.shape).astype(np.int64)
    return V, F

def load_mesh(path, name="imported"):
    print(f"GLM: loading pregenerated triangular mesh from {path}")
    if not gmsh.isInitialized():
        gmsh.initialize()
    gmsh.model.add(name)      
    gmsh.merge(path)          

    etypes, etags_list, enodes_list = gmsh.model.mesh.getElements(dim=2, tag=-1)
    print(f"GLM: loaded mesh with {len(etags_list[0])} triangular elements")
    return name

def save_result(path, result, all_s, sing_pos=None):
    from crossfield.new_viz import edge_cross_vectors, edge_dof_vectors
    from crossfield.singularities import triangle_cross_vectors
    mesh = result.fem.mesh
    mid, pd1, pd2, norm_e = edge_cross_vectors(result)
    mid_d, dir_d, norm_d = edge_dof_vectors(result)

    elen = np.linalg.norm(mesh.V[mesh.EV[:, 1]] - mesh.V[mesh.EV[:, 0]], axis=1)
    s = all_s.interior
    np.savez_compressed(
        path,
        V=mesh.V, F=mesh.F, x=result.x, eps=result.eps,
        norm_f=triangle_cross_vectors(result)[2],          # |F| по граням
        e_mid=mid, e_pd1=pd1, e_pd2=pd2, e_norm=norm_e, e_len=elen,
        s_vertex=s.vertex, s_triangle=s.triangle, s_position=s.position,
        s_index=s.index, s_suspicious=s.suspicious,
        s_pos_edge=(s.position if sing_pos is None else sing_pos),
        c_ids=all_s.corner_ids, c_index=all_s.corner_index,
        total=all_s.total, chi=all_s.chi, residual=all_s.residual, e_dir=dir_d
    )

def load_result(path):
    from crossfield.singularities import Singularities, AllSingularities
    d = np.load(path)
    s = Singularities(d["s_vertex"], d["s_triangle"], d["s_position"],
                      d["s_index"], d["s_suspicious"])
    all_s = AllSingularities(s, d["c_ids"], d["c_index"],
                             float(d["total"]), int(d["chi"]), float(d["residual"]))
    
    return d, all_s


class Timer:
    def __init__(self, message=None):
        self.start = None
        self.elapsed = None
        self.message = message

    def __enter__(self):
        self.start = time.perf_counter()
        return self
    
    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        if self.message is not None:
            print(f"GLM [timer for {self.message}]: elapsed {self.elapsed:.6f} s")
        else:
            print(f"GLM [timer]: elapsed{self.elapsed:.6f} s")

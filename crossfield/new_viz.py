"""Визуализация триангуляции и сингулярностей кросс-поля (pyvista)."""
import numpy as np
import pyvista as pv


def to_polydata(V, F):
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    if hasattr(pv.PolyData, "from_regular_faces"):        # pyvista >= 0.43
        return pv.PolyData.from_regular_faces(V, F)
    faces = np.column_stack([np.full(len(F), 3, dtype=np.int64), F]).ravel()
    return pv.PolyData(V, faces)


def _balls(P, radius):
    """сферы в заданных точках; координаты не сдвигаются"""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if not len(P):
        return None
    geom = pv.Sphere(radius=radius, theta_resolution=16, phi_resolution=16)
    return pv.PolyData(P).glyph(geom=geom, scale=False, orient=False)


def _fmt(q):
    return f"{int(round(4 * q)):+d}/4"


# OLD
# def crosses_polydata(cent, pd1, pd2, r):
#     """крест на треугольник: два отрезка cent +- r*pd1 и cent +- r*pd2"""
#     cent = np.asarray(cent, dtype=np.float64)
#     pts = np.stack([cent - r * pd1, cent + r * pd1,
#                     cent - r * pd2, cent + r * pd2], axis=1).reshape(-1, 3)
#     pairs = np.arange(4 * len(cent), dtype=np.int64).reshape(-1, 2)
#     lines = np.column_stack([np.full(len(pairs), 2, dtype=np.int64), pairs]).ravel()
#     return pv.PolyData(pts, lines=lines)

def crosses_polydata(cent, pd1, pd2, r):
    """r — скаляр ИЛИ массив (k,) полудлин плечей."""
    cent = np.asarray(cent, dtype=np.float64).reshape(-1, 3)
    pd1 = np.asarray(pd1, dtype=np.float64).reshape(-1, 3)
    pd2 = np.asarray(pd2, dtype=np.float64).reshape(-1, 3)

    r = np.asarray(r, dtype=np.float64)
    if r.ndim == 0:                       # скаляр -> одинаковое плечо всем
        r = np.full(len(cent), float(r))
    r = r.reshape(-1, 1)                  # (k,1) -> корректноbroadcast в (k,3)

    pts = np.stack([cent - r * pd1, cent + r * pd1,
                    cent - r * pd2, cent + r * pd2], axis=1).reshape(-1, 3)
    pairs = np.arange(4 * len(cent), dtype=np.int64).reshape(-1, 2)
    lines = np.column_stack([np.full(len(pairs), 2, dtype=np.int64), pairs]).ravel()
    return pv.PolyData(pts, lines=lines)

def view_singularities(V, F, sing=None, *, crosses=None, cross_scale=0.2,
                       sing_pos=None,                      # <<< добавить
                       labels=True, show_vertices=True, show_suspicious=True,
                       show_triangles=False, opacity=1.0, radius_frac=0.012,
                       screenshot=None, cpos="iso", window_size=(1200, 900)):
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    surf = to_polydata(V, F)
    r = radius_frac * float(np.linalg.norm(np.ptp(V, axis=0)))

    all_s = None
    if sing is not None and hasattr(sing, "interior"):
        all_s, sing = sing, sing.interior

    p = pv.Plotter(window_size=window_size)
    _add(p, surf, color="lightgray", show_edges=True, edge_color="gray",
         line_width=1, opacity=opacity)

    edges = surf.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                       manifold_edges=False)
    _add(p, edges, color="black", line_width=3)

    if crosses is not None:
        cent, pd1, pd2 = crosses
        h = float(np.median(np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1)))
        _add(p, crosses_polydata(cent, pd1, pd2, cross_scale * h),
             color="black", line_width=2, render_lines_as_tubes=True, name="crosses")

    legend = []

    if sing is not None and len(sing):
        print("GLM: if sing is not None and len(sing):...")
        q = np.asarray(sing.index, dtype=np.float64)
        base = sing.position if sing_pos is None else sing_pos
        pos = np.asarray(base, dtype=np.float64).reshape(-1, 3)

        plus_count = np.sum(q > 0)
        minus_count = np.sum(q < 0)
        for mask, color, tag in ((q > 0, "crimson", "+"), (q < 0, "royalblue", "-")):
            if mask.any():
                _add(p, _balls(pos[mask], r), color=color,
                     smooth_shading=True, name=f"sing{tag}")
                legend.append([f"{tag}1/4 singularity", color])
        # if labels:
            # p.add_point_labels(pos, [_fmt(v) for v in q], font_size=18, bold=True,
            #                    text_color="black", shape=None, show_points=False,
            #                    always_visible=True, margin=0)
        if show_vertices:
            _add(p, _balls(V[np.asarray(sing.vertex, np.int64)], 0.35 * r),
                 color="black", name="sing_vertex")
            legend.append(["vertex of singularity", "black"])
        if show_triangles:
            _add(p, surf.extract_cells(np.asarray(sing.triangle, np.int64)),
                 color="yellow", name="sing_tri")

    if show_suspicious and sing is not None and len(sing.suspicious):
        _add(p, _balls(V[np.asarray(sing.suspicious, np.int64)], 0.6 * r),
             color="orange", name="suspicious")
        legend.append(["suspicious", "orange"])

    if all_s is not None and len(all_s.corner_ids):
        print("GLM: if all_s is not None and len(all_s.corner_ids):...")
        cq = np.asarray(all_s.corner_index, dtype=np.float64)
        cp = V[np.asarray(all_s.corner_ids, np.int64)]
        print("GLM: cp.shape=", cp.shape, "cq.shape=", cq.shape)
        for mask, color, tag in ((cq > 0, "seagreen", "corner +"),
                                 (cq < 0, "magenta", "corner -")):
            if mask.any():
                _add(p, _balls(cp[mask], 0.8 * r), color=color, name=tag)
                legend.append([tag, color])
        if labels:
            p.add_point_labels(cp, [_fmt(v) for v in cq], font_size=16,
                               text_color="black", shape=None, show_points=False,
                               always_visible=True, margin=0)

    info = f"V={len(V)}  F={len(F)}  {'CLOSED' if edges.n_points == 0 else 'open'}"
    if all_s is not None:
        info += (f"\nsum={all_s.total:+.4f}  chi={all_s.chi}"
                 f"  residual={all_s.residual:+.2e}\n")
        info += f"\npositive sing. count = {plus_count}, negative sing. count = {minus_count}"
    p.add_text(info, font_size=12, color="black", position="upper_left")

    if legend:
        p.add_legend(legend, bcolor=None, size=(0.15, 0.15))

    def on_pick(pt):
        i = int(np.argmin(((V - np.asarray(pt)) ** 2).sum(1)))
        print(f"vertex {i}: {V[i]}")

    p.enable_point_picking(callback=on_pick, font_size=10, tolerance=0.01,
                           show_message="клик по сетке -> индекс вершины")
    p.camera_position = cpos
    #p.show(screenshot=screenshot) # ЗАКОМЕНТИЛ
    return p


def _add(p, obj, **kw):
    """add_mesh, пропускающий None и пустые меши"""
    if obj is None or getattr(obj, "n_points", 0) == 0:
        return None
    return p.add_mesh(obj, **kw)

def edge_cross_vectors(result):
    """(mid, pd1, pd2, norm) по одному на ребро.

    Крест в середине каждого ребра, восстановленный из фрейма треугольника.
    Общее ребро даёт одну и ту же физическую величину с обеих сторон, поэтому
    дубликаты схлопываются (заодно это проверка калибровки).
    """
    mesh = result.fem.mesh
    Fn = result.fem.local_nodal(result.x)          # (m,3,2) в фрейме ребра 0
    V, F, FE, EV, nrm = mesh.V, mesh.F, mesh.FE, mesh.EV, mesh.normal
    ne = len(EV)

    e0 = FE[:, 0]                                   # локальное ребро 0 каждого треугольника
    d0 = V[EV[e0, 1]] - V[EV[e0, 0]]
    d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
    t0 = np.cross(nrm, d0)

    G = FE                                          # (m,3) глобальные номера рёбер
    mid = 0.5 * (V[EV[G, 0]] + V[EV[G, 1]])         # (m,3,3) середины
    phi = np.arctan2(Fn[..., 1], Fn[..., 0]) / 4.0  # (m,3) угол креста

    pd1 = (np.cos(phi)[..., None] * d0[:, None, :]
           + np.sin(phi)[..., None] * t0[:, None, :])          # (m,3,3)
    pd2 = np.cross(nrm[:, None, :], pd1)

    mid_e = np.zeros((ne, 3)); p1 = np.zeros((ne, 3)); p2 = np.zeros((ne, 3))
    norm_e = np.zeros(ne)
    idx = G.ravel()
    mid_e[idx] = mid.reshape(-1, 3)
    p1[idx] = pd1.reshape(-1, 3)
    p2[idx] = pd2.reshape(-1, 3)
    norm_e[idx] = np.linalg.norm(Fn, axis=2).ravel()
    return mid_e, p1, p2, norm_e

def view_crossfield(result, sing=None, sing_pos=None, *, smooth=True, cmap="jet",
                    show_edges=False, colorbar_title="Crossfield",
                    marker_size_frac=0.010, cpos=None, window_size=(900, 700),
                    screenshot=None):
    from crossfield.singularities import all_singularities, triangle_cross_vectors
    mesh = result.fem.mesh
    V, F = mesh.V, mesh.F
    surf = to_polydata(V, F)
    surf.cell_data["F"] = triangle_cross_vectors(result)[2]   # |F| в центроидах
    if smooth:
        surf = surf.cell_data_to_point_data()                 # гладкая интерполяция

    p = pv.Plotter(window_size=window_size)
    p.add_mesh(surf, scalars="F", cmap=cmap, show_edges=show_edges,
                scalar_bar_args=dict(
                    title=colorbar_title, n_labels=3, fmt="%.3f",
                    vertical=False,                 # горизонтально, как в Gmsh
                    width=0.5, height=0.08,
                    position_x=0.25, position_y=0.04,
                    title_font_size=16, label_font_size=13))

    if sing is not None and len(sing):
        pos = (np.asarray(sing_pos, float).reshape(-1, 3) if sing_pos is not None
               else np.asarray(sing.position, float).reshape(-1, 3))
        r = marker_size_frac * float(np.linalg.norm(np.ptp(V, axis=0)))
        _add(p, _balls(pos, r), color="black", smooth_shading=True, name="sing")

    if cpos is not None:
        p.camera_position = cpos
    p.show(screenshot=screenshot)
    return p

def singularity_edge_positions(result, sing):
    """Середина ребра звезды вершины-владельца, на котором |DOF| минимален."""
    mesh = result.fem.mesh
    V, F, FE, EV = mesh.V, mesh.F, mesh.FE, mesh.EV
    _, _, _, norm_e = edge_cross_vectors(result)          # |F| на каждом ребре

    # vertex -> треугольники звезды (CSR один раз)
    flat = F.ravel()
    tri_ids = np.repeat(np.arange(len(F)), 3)
    order = np.argsort(flat, kind="stable")
    ptr = np.searchsorted(flat[order], np.arange(len(V) + 1))

    out = np.zeros((len(sing.vertex), 3))
    for j, v in enumerate(np.asarray(sing.vertex, np.int64)):
        tris = tri_ids[order[ptr[v]:ptr[v + 1]]]
        g = FE[tris].ravel()                              # рёбра звезды
        inc = (EV[g] == v).any(axis=1)                    # только инцидентные v
        g = g[inc]
        e = g[np.argmin(norm_e[g])]
        out[j] = 0.5 * (V[EV[e, 0]] + V[EV[e, 1]])
    return out

def edge_dof_vectors(result):
    mesh = result.fem.mesh
    Fn = result.fem.local_nodal(result.x)
    V, F, FE, EV, nrm = mesh.V, mesh.F, mesh.FE, mesh.EV, mesh.normal
    ne = len(EV)

    e0 = FE[:, 0]
    d0 = V[EV[e0, 1]] - V[EV[e0, 0]]
    d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
    t0 = np.cross(nrm, d0)

    G = FE
    mid = 0.5 * (V[EV[G, 0]] + V[EV[G, 1]])
    phi = np.arctan2(Fn[..., 1], Fn[..., 0])          # 4θ в фрейме ребра 0

    alpha = np.arctan2(d0[:, 1], d0[:, 0])            # ориентация ребра 0 (плоский случай)
    phi_phys = phi + 3.0 * alpha[:, None]             # <<< недостающие 3α (4-кратность)

    dirv = (np.cos(phi_phys)[..., None] * d0[:, None, :]
            + np.sin(phi_phys)[..., None] * t0[:, None, :])
    norm = np.linalg.norm(Fn, axis=2)

    mid_e = np.zeros((ne, 3)); dir_e = np.zeros((ne, 3)); norm_e = np.zeros(ne)
    idx = G.ravel()
    mid_e[idx] = mid.reshape(-1, 3)
    dir_e[idx] = dirv.reshape(-1, 3)
    norm_e[idx] = norm.ravel()
    return mid_e, dir_e, norm_e


def arrows_polydata(mid, dirv, length, thickness=1.0):
    """thickness — множитель радиуса древка/наконечника (длина не меняется)."""
    mid = np.asarray(mid, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(dirv, dtype=np.float64).reshape(-1, 3)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-16)
    L = np.broadcast_to(np.asarray(length, dtype=np.float64), (len(mid),))

    arrow = pv.Arrow()                      # единичная стрелка вдоль +Z
    if thickness != 1.0:
        arrow.points[:, :2] *= thickness    # локальные x,y = радиус; z = длина, не трогаем

    cloud = pv.PolyData(mid)
    cloud["vec"] = d * L[:, None]
    return cloud.glyph(orient="vec", scale="vec", geom=arrow, factor=1.0)


def view_field(V, F, sing=None, *, result=None, norm=None, crosses=None,
               sing_pos=None, cmap=False, smooth=True, cmap_name="jet",
               colorbar_title="Crossfield", cross_scale=0.2,
               vectors=False, vector_scale=0.35, vector_by_norm=False,   # <<< новое
               labels=False, show_vertices=True, show_suspicious=True,
               show_triangles=False, opacity=1.0, radius_frac=0.012,
               cpos="iso", window_size=(1200, 900), screenshot=None, vectors_data=None, vector_thickness=2.0):
    from crossfield.singularities import triangle_cross_vectors

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    surf = to_polydata(V, F)
    r = radius_frac * float(np.linalg.norm(np.ptp(V, axis=0)))

    all_s = None
    if sing is not None and hasattr(sing, "interior"):
        all_s, sing = sing, sing.interior

    # данные для |F| и крестов, если не переданы явно
    if result is not None:
        if norm is None:
            norm = triangle_cross_vectors(result)[2]
        if crosses is None:
            crosses = edge_cross_vectors(result)[:3]

    p = pv.Plotter(window_size=window_size)
    actors = {}

    def add(name, obj, **kw):
        if obj is None or getattr(obj, "n_points", 0) == 0:
            actors[name] = None
            return None
        actors[name] = p.add_mesh(obj, name=name, **kw)
        return actors[name]

    # --- две базы: серая и раскрашенная по |F| ---
    add("base_gray", surf, color="lightgray", show_edges=True,
        edge_color="gray", line_width=1, opacity=opacity)

    sb = None
    if norm is not None:
        sf = to_polydata(V, F)
        sf.cell_data["F"] = np.asarray(norm, float)
        if smooth:
            sf = sf.cell_data_to_point_data()
        add("base_F", sf, scalars="F", cmap=cmap_name, show_edges=False,
            scalar_bar_args=dict(title=colorbar_title, n_labels=3, fmt="%.3f",
                                 vertical=False, width=0.5, height=0.08,
                                 position_x=0.25, position_y=0.04,
                                 title_font_size=16, label_font_size=13))
        sb = p.scalar_bar

    edges = surf.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                       manifold_edges=False)
    add("boundary", edges, color="black", line_width=3)

    # --- кресты на рёбрах ---
    if crosses is not None:
        if len(crosses) == 4:
            cent, pd1, pd2, rr = crosses
        else:
            cent, pd1, pd2 = crosses
            h = float(np.median(np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1)))
            rr = cross_scale * h
        add("crosses", crosses_polydata(cent, pd1, pd2, rr),
            color="black", line_width=2, render_lines_as_tubes=True)
            

    vec = vectors_data
    if vec is None and result is not None:
        vec = edge_dof_vectors(result)
    if vec is not None:                                 # слой создаётся ВСЕГДА при наличии данных
        mid, dirv, nv = vec
        h = float(np.median(np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1)))
        L = (vector_scale * nv) if vector_by_norm else (vector_scale * h)
        add("vectors", arrows_polydata(mid, dirv, L, thickness=vector_thickness),
            color="darkgreen")

    # --- сингулярности ---
    if sing is not None and len(sing):
        q = np.asarray(sing.index, dtype=np.float64)
        base = sing.position if sing_pos is None else sing_pos
        pos = np.asarray(base, dtype=np.float64).reshape(-1, 3)
        for mask, color, tag in ((q > 0, "crimson", "+"), (q < 0, "royalblue", "-")):
            if mask.any():
                add(f"sing{tag}", _balls(pos[mask], r), color=color, smooth_shading=True)
        if show_vertices:
            add("sing_vertex", _balls(V[np.asarray(sing.vertex, np.int64)], 0.35 * r),
                color="black")
        if show_triangles:
            add("sing_tri", surf.extract_cells(np.asarray(sing.triangle, np.int64)),
                color="yellow")

    if sing is not None and len(sing.suspicious):
        add("suspicious", _balls(V[np.asarray(sing.suspicious, np.int64)], 0.6 * r),
            color="orange")

    if all_s is not None and len(all_s.corner_ids):
        cq = np.asarray(all_s.corner_index, dtype=np.float64)
        cp = V[np.asarray(all_s.corner_ids, np.int64)]
        for mask, color, tag in ((cq > 0, "seagreen", "corner +"),
                                 (cq < 0, "magenta", "corner -")):
            if mask.any():
                add(tag, _balls(cp[mask], 0.8 * r), color=color)
        if labels:
            p.add_point_labels(cp, [_fmt(v) for v in cq], font_size=16,
                               text_color="black", shape=None, show_points=False,
                               always_visible=True, margin=0)

    # --- дебаг-текст и легенда ---
    info = f"\n\nV={len(V)}  F={len(F)}  {'CLOSED' if edges.n_points == 0 else 'open'}"
    if all_s is not None:
        info += (f"\nsum={all_s.total:+.4f}  chi={all_s.chi}"
                 f"  residual={all_s.residual:+.2e}")
    info += f"neg. sing. count = {(q<0).sum()}, pos. sing. count = {(q>0).sum()}"
    info += "\n\n Hotkey controls:"
    info += ("\n[s] sing   [x] crosses   [v] vectors     [c] colormap\n "
             "[u] suspicious   [t] text   [l] legend")
    tx = p.add_text(info, font_size=12, color="black", position="upper_left")

    lg = None
    legend = [[f"{t}1/4 singularity", c] for t, c in (("+", "crimson"), ("-", "royalblue"))]
    if show_vertices:
        legend.append(["vertex of singularity", "black"])
    if show_suspicious:
        legend.append(["suspicious", "orange"])
    if legend:
        lg = p.add_legend(legend, bcolor=None, size=(0.15, 0.15))

    # --- состояние и переключение ---
    state = dict(sing=True, crosses=True, suspicious=show_suspicious,
                 text=True, legend=True, cmap=cmap, vectors=vectors)

    def set_vis(name, vis):
        a = actors.get(name)
        if a is not None:
            a.SetVisibility(bool(vis))

    def apply_state():
        set_vis("base_gray", not state["cmap"])
        set_vis("base_F", state["cmap"])
        if sb is not None:
            sb.SetVisibility(state["cmap"])
        for n in ("sing+", "sing-", "sing_vertex", "sing_tri", "corner +", "corner -"):
            set_vis(n, state["sing"])
        set_vis("crosses", state["crosses"])
        set_vis("suspicious", state["suspicious"])
        set_vis("vectors", state["vectors"]) 
        if tx is not None:
            tx.SetVisibility(state["text"])
        if lg is not None:
            lg.SetVisibility(state["legend"])

    def toggle(name):
        cp = p.camera_position          # запомнить ракурс/зум
        state[name] = not state[name]
        apply_state()
        p.render()
        p.camera_position = cp   

    for key, name in (("s", "sing"), ("x", "crosses"), ("c", "cmap"),
                      ("u", "suspicious"), ("t", "text"), ("l", "legend"), ("v", "vectors")):
        p.add_key_event(key, lambda n=name: toggle(n))

    def on_pick(pt):
        i = int(np.argmin(((V - np.asarray(pt)) ** 2).sum(1)))
        print(f"vertex {i}: {V[i]}")

    p.enable_point_picking(callback=on_pick, font_size=10, tolerance=0.01,
                           show_message="клик по сетке -> индекс вершины")
    p.camera_position = cpos
    apply_state()
    p.show(screenshot=screenshot)
    return p
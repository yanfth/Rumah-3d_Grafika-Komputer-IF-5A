import pygame
import numpy as np
import math

pygame.init()

# ---------- PENGATURAN LAYAR DAN WARNA ----------
WIDTH = 960
HEIGHT = 680
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Rumah 3D Minimalis")

BG_COLOR = (234, 236, 240)
TEXT_DARK = (32, 38, 48)
TEXT_MUTED = (112, 122, 130)
WIRE_COLOR = (55, 70, 95)

COLORS = {
    "base_top": np.array([134, 126, 122]),
    "base_side": np.array([112, 104, 100]),
    "tile_light": np.array([226, 224, 220]),
    "tile_dark": np.array([198, 196, 192]),
    "plinth": np.array([124, 116, 112]),
    "wall": np.array([246, 245, 242]),
    "roof": np.array([108, 116, 130]),
    "roof_rib": np.array([92, 100, 114]),
    "roof_trim": np.array([128, 136, 148]),
    "chimney": np.array([246, 245, 242]),
    "chimney_hole": np.array([75, 80, 88]),
    "frame_white": np.array([248, 248, 246]),
    "glass_dark": np.array([105, 115, 126]),
    "muntin": np.array([48, 52, 58]),
    "door_panel": np.array([216, 218, 222]),
    "step": np.array([205, 208, 212]),
    "trunk": np.array([58, 46, 38]),
    "pine_1": np.array([214, 162, 36]),
    "pine_2": np.array([228, 178, 44]),
    "pine_3": np.array([240, 194, 54]),
    "pine_4": np.array([248, 208, 68]),
    "bush_dark": np.array([62, 98, 56]),
    "bush_mid": np.array([92, 134, 72]),
    "bush_light": np.array([122, 164, 88]),
}

# ---------- MATRIKS TRANSFORMASI 3D DAN PROYEKSI 2D ----------
def translation_3d(tx, ty, tz):
    return np.array([
        [1, 0, 0, tx],
        [0, 1, 0, ty],
        [0, 0, 1, tz],
        [0, 0, 0, 1],
    ], dtype=float)

def scaling_3d(sx, sy, sz):
    return np.array([
        [sx, 0, 0, 0],
        [0, sy, 0, 0],
        [0, 0, sz, 0],
        [0, 0, 0, 1],
    ], dtype=float)

def rotation_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [1, 0, 0, 0],
        [0, c, -s, 0],
        [0, s, c, 0],
        [0, 0, 0, 1],
    ], dtype=float)

def rotation_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [c, 0, s, 0],
        [0, 1, 0, 0],
        [-s, 0, c, 0],
        [0, 0, 0, 1],
    ], dtype=float)

def rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [c, -s, 0, 0],
        [s, c, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=float)

# ---------- PROYEKSI 3D KE 2D ----------
def project_points(points_3d, fov=740.0, camera_dist=640.0):
    z_shifted = points_3d[:, 2] + camera_dist
    safe_z = np.maximum(z_shifted, 1.0)
    factor = fov / safe_z
    x_2d = points_3d[:, 0] * factor + WIDTH * 0.5
    y_2d = points_3d[:, 1] * factor + HEIGHT * 0.5
    return np.column_stack((x_2d, y_2d)), z_shifted

# ---------- PEMBENTUKAN MESH DASAR: KUBUS & PRISMA ----------

# ---------- MEMASTIKAN FACE MENGARAH KE LUAR ----------
def ensure_outward_normals(vertices, faces):
    pts = vertices[:, :3]
    mesh_center = np.mean(pts, axis=0)
    fixed_faces = []
    for face in faces:
        face_center = np.mean(pts[list(face)], axis=0)
        p0 = pts[face[0]]
        p1 = pts[face[1]]
        p_last = pts[face[-1]]
        normal = np.cross(p1 - p0, p_last - p0)
        if np.dot(normal, face_center - mesh_center) < 0:
            fixed_faces.append(face[::-1])
        else:
            fixed_faces.append(face)
    return vertices, fixed_faces

# ---------- MEMECAH FACE SEGIEMPAT MENJADI GRID N X N ----------
def subdivide_quad_mesh(vertices, faces, n=3):
    if n <= 1:
        return vertices, faces
    pts = vertices[:, :3]
    new_verts = []
    new_faces = []
    vert_map = {}

    def get_vid(pt):
        key = (round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4))
        if key not in vert_map:
            vert_map[key] = len(new_verts)
            new_verts.append([float(pt[0]), float(pt[1]), float(pt[2]), 1.0])
        return vert_map[key]

    for face in faces:
        if len(face) != 4:
            new_faces.append(tuple(get_vid(pts[idx]) for idx in face))
            continue
        p0, p1, p2, p3 = pts[face[0]], pts[face[1]], pts[face[2]], pts[face[3]]
        grid = []
        for i in range(n + 1):
            u = i / n
            row = []
            for j in range(n + 1):
                v = j / n
                pt = (1 - u) * (1 - v) * p0 + u * (1 - v) * p1 + u * v * p2 + (1 - u) * v * p3
                row.append(get_vid(pt))
            grid.append(row)
        for i in range(n):
            for j in range(n):
                new_faces.append((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))

    return np.array(new_verts, dtype=float), new_faces

# ---------- PEMBENTUKAN KUBUS/BALOK 3D ----------
def create_cube_mesh(wx, wy, wz, subdiv=1):
    hx, hy, hz = wx * 0.5, wy * 0.5, wz * 0.5
    vertices = np.array([
        [-hx, -hy, -hz, 1],  
        [ hx, -hy, -hz, 1],  
        [ hx,  hy, -hz, 1],  
        [-hx,  hy, -hz, 1],  
        [-hx, -hy,  hz, 1],  
        [ hx, -hy,  hz, 1],  
        [ hx,  hy,  hz, 1],  
        [-hx,  hy,  hz, 1],  
    ], dtype=float)

    faces = [
        (0, 1, 2, 3),  # Depan
        (5, 4, 7, 6),  # Belakang
        (4, 0, 3, 7),  # Kiri
        (1, 5, 6, 2),  # Kanan
        (4, 5, 1, 0),  # Atas
        (3, 2, 6, 7),  # Bawah
    ]
    if subdiv > 1:
        vertices, faces = subdivide_quad_mesh(vertices, faces, subdiv)
    return ensure_outward_normals(vertices, faces)

# ---------- PEMBENTUKAN PRISMA SEGITIGA 3D ----------
def create_prism_mesh(width, height, length, axis="x"):
    hw = width * 0.5
    hh = height * 0.5
    hl = length * 0.5

    if axis == "z":
        vertices = np.array([
            [-hw,  hh, -hl, 1],  
            [ hw,  hh, -hl, 1],  
            [0, -hh, -hl, 1],  
            [-hw,  hh,  hl, 1],  
            [ hw,  hh,  hl, 1],  
            [0, -hh,  hl, 1], 
        ], dtype=float)
    else:
        vertices = np.array([
            [-hl,  hh, -hw, 1],  
            [-hl,  hh,  hw, 1],  
            [-hl, -hh, 0, 1],  
            [ hl,  hh, -hw, 1],  
            [ hl,  hh,  hw, 1], 
            [ hl, -hh, 0, 1],  
        ], dtype=float)

    faces = [
        (0, 1, 2),     # Segitiga ujung 1
        (4, 3, 5),     # Segitiga ujung 2
        (0, 2, 5, 3),  # Bidang miring 1
        (2, 1, 4, 5),  # Bidang miring 2
        (0, 3, 4, 1),  # Alas bawah
    ]
    return ensure_outward_normals(vertices, faces)

# ---------- PEMBENTUKAN KERUCUT TERPANCUNG 3D ----------
def create_polygonal_prism_mesh(r_top, r_bottom, height, sides=8):
    y_top = -height * 0.5
    y_bot = height * 0.5

    verts = []
    
    for j in range(sides):
        ang = 2.0 * math.pi * j / sides
        verts.append([r_top * math.cos(ang), y_top, r_top * math.sin(ang), 1.0])
    for j in range(sides):
        ang = 2.0 * math.pi * j / sides
        verts.append([r_bottom * math.cos(ang), y_bot, r_bottom * math.sin(ang), 1.0])

    faces = []

    for j in range(sides):
        nj = (j + 1) % sides
        faces.append((j, nj, sides + nj, sides + j))
        
    if r_top > 0.5:
        faces.append(tuple(range(sides - 1, -1, -1)))

    if r_bottom > 0.5:
        faces.append(tuple(range(sides, 2 * sides)))

    return ensure_outward_normals(np.array(verts, dtype=float), faces)

# ---------- PENGGABUNGAN OBJEK 3D RUMAH ----------
def build_scene():
    parts = []

    # ---------- MENAMBAH OBJEK 3D ----------
    def add(mesh, tx, ty, tz, color_key, material="matte", rx=0.0, ry=0.0, rz=0.0, layer=10):
        M = (
            translation_3d(tx, ty, tz)
            @ rotation_y(ry)
            @ rotation_x(rx)
            @ rotation_z(rz)
        )
        parts.append((layer, mesh, M, COLORS[color_key], material))

    # ---------- ALAS PLATFORM ----------
    add(create_cube_mesh(284, 12, 264, subdiv=4), 0, 74, 0, "base_side", layer=0)  # Balok alas bawah
    add(create_cube_mesh(282, 2, 262, subdiv=4), 0, 68, 0, "base_top", layer=1)    # Balok permukaan tanah

    # ---------- JALAN SETAPAK ----------
    for row in range(4):
        for col in range(3):
            tx = -26.0 + col * 14.0
            tz = -79.0 - row * 14.0
            col_key = "tile_light" if (row + col) % 2 == 0 else "tile_dark"
            add(create_cube_mesh(12.5, 2.0, 12.5), tx, 66.8, tz, col_key, layer=2)  # Balok ubin batu

    # ---------- PONDASI DAN BADAN RUMAH ----------
    hx, hz = -12.0, -4.0

    # ---------- PONDASI BAWAH ----------
    add(create_cube_mesh(134, 8, 104, subdiv=3), hx, 63, hz, "plinth", layer=10)

    # ---------- DINDING BAWAH ----------
    add(create_cube_mesh(132, 62, 102, subdiv=4), hx, 28, hz, "wall", layer=10)

    # ---------- DINDING SEGITIGA ATAS ----------
    gable_verts, gable_faces = create_prism_mesh(width=102, height=54, length=132, axis="x")
    gable_verts, gable_faces = subdivide_quad_mesh(gable_verts, gable_faces, n=3)
    add(ensure_outward_normals(gable_verts, gable_faces), hx, -30, hz, "wall", layer=10)

    # ---------- ATAP BERGARIS ----------
    roof_w = 116.0   
    roof_h = 58.0    
    roof_l = 144.0  
    half_w = roof_w * 0.5
    slope_len = math.hypot(half_w, roof_h)
    slope_ang = math.atan2(roof_h, half_w)

    # ---------- ATAP ----------
    roof_panel = create_cube_mesh(roof_l, 4.5, slope_len, subdiv=4)
    for side in (-1, 1):
        M_slope = (
            translation_3d(hx, -30.5, hz + side * (half_w * 0.5))
            @ rotation_x(-side * slope_ang)
        )
        parts.append((10, roof_panel, M_slope, COLORS["roof"], "roof"))

        # ---------- GARIS-GARIS ATAP ----------
        rib_mesh = create_cube_mesh(2.0, 2.2, slope_len - 2.0, subdiv=3)
        num_ribs = 11
        for r_idx in range(num_ribs):
            rx_offset = -roof_l * 0.44 + r_idx * (roof_l * 0.88 / (num_ribs - 1))
            M_rib = (
                translation_3d(hx + rx_offset, -30.5, hz + side * (half_w * 0.5))
                @ rotation_x(-side * slope_ang)
                @ translation_3d(0.0, -2.8, 0.0)
            )
            parts.append((11, rib_mesh, M_rib, COLORS["roof_rib"], "roof"))

    # ---------- PUNCAK ATAP ----------
    add(create_cube_mesh(roof_l + 1.0, 3.8, 5.0), hx, -60.5, hz, "roof_trim", layer=11)

    # ---------- CEROBONG ASAP ----------
    add(create_cube_mesh(17, 28, 15), hx - 10.0, -64.0, hz + 8.0, "chimney", layer=10)
    add(create_cube_mesh(19, 3, 17), hx - 10.0, -78.5, hz + 8.0, "frame_white", layer=11)
    add(create_cube_mesh(12, 2, 10), hx - 10.0, -79.5, hz + 8.0, "chimney_hole", layer=12)

    # ---------- PINTU, TANGGA, JENDELA ----------
    front_z = hz - 51.0  
    right_x = hx + 66.0  

    # ---------- PINTU ----------
    add(create_cube_mesh(28, 38, 3.0), hx, 40, front_z - 0.5, "frame_white", layer=11)
    add(create_cube_mesh(22, 35, 2.5), hx, 41.5, front_z - 1.2, "door_panel", layer=12)
    add(create_cube_mesh(3.5, 34, 2.8), hx - 8.0, 41.5, front_z - 1.5, "glass_dark", material="glass", layer=13)

    # ---------- TANGGA ----------
    add(create_cube_mesh(32, 4.5, 12), hx, 61.5, front_z - 6.0, "step", layer=10)
    add(create_cube_mesh(36, 4.5, 19), hx, 65.5, front_z - 9.5, "tile_light", layer=10)

    # ---------- JENDELA ----------
    def add_window_z(wx_pos, wy_pos, w_width=23.0, w_height=25.0):
        add(create_cube_mesh(w_width, w_height, 3.0), wx_pos, wy_pos, front_z - 0.6, "frame_white", layer=11)
        add(create_cube_mesh(w_width - 5.0, w_height - 5.0, 3.2), wx_pos, wy_pos, front_z - 1.2, "glass_dark", material="glass", layer=12)
        add(create_cube_mesh(w_width - 5.0, 2.0, 3.5), wx_pos, wy_pos, front_z - 1.6, "muntin", layer=13)
        add(create_cube_mesh(2.0, w_height - 5.0, 3.5), wx_pos, wy_pos, front_z - 1.6, "muntin", layer=13)

    def add_window_x(wz_pos, wy_pos, w_depth=23.0, w_height=25.0):
        add(create_cube_mesh(3.0, w_height, w_depth), right_x + 0.6, wy_pos, wz_pos, "frame_white", layer=11)
        add(create_cube_mesh(3.2, w_height - 5.0, w_depth - 5.0), right_x + 1.2, wy_pos, wz_pos, "glass_dark", material="glass", layer=12)
        add(create_cube_mesh(3.5, 2.0, w_depth - 5.0), right_x + 1.6, wy_pos, wz_pos, "muntin", layer=13)
        add(create_cube_mesh(3.5, w_height - 5.0, 2.0), right_x + 1.6, wy_pos, wz_pos, "muntin", layer=13)

    # ---------- JENDELA DEPAN ----------
    add_window_z(hx - 38.0, 30.0)
    add_window_z(hx + 38.0, 30.0)

    # ---------- JENDELA SAMPING ----------
    add_window_x(hz - 24.0, 30.0)
    add_window_x(hz + 24.0, 30.0)
    add_window_x(hz, -22.0, w_depth=12.0, w_height=19.0)

    # ---------- POHON CEMARA ----------
    def add_pine_tree(tx, tz, scale=1.0):
        # ---------- BATANG POHON ----------
        trunk_h = 30.0 * scale
        add(create_cube_mesh(3.8 * scale, trunk_h, 3.8 * scale), tx, 67.0 - trunk_h * 0.5, tz, "trunk", layer=10)

        # ---------- DAUN CEMARA ----------
        tiers = [
            (25.0, 7.0, 22.0, 34.0, "pine_1"),
            (22.0, 6.0, 20.0, 47.0, "pine_2"),
            (18.5, 5.0, 18.0, 59.0, "pine_3"),
            (14.5, 3.5, 16.0, 70.0, "pine_3"),
            (10.0, 1.0, 14.0, 80.0, "pine_4"),
        ]
        for r_bot, r_top, h_tier, y_height, col_key in tiers:
            cone = create_polygonal_prism_mesh(r_top * scale, r_bot * scale, h_tier * scale, sides=8)
            add(cone, tx, 67.0 - y_height * scale, tz, col_key, layer=10)

    # ---------- 3 POHON CEMARA ----------
    add_pine_tree(-108.0, -36.0, scale=1.02)
    add_pine_tree(94.0, -56.0, scale=0.96)
    add_pine_tree(104.0, 48.0, scale=1.02)

    # ---------- SEMAK-SEMAK ----------
    def add_bush(bx, bz, radius, height, color_key):
        mesh = create_polygonal_prism_mesh(radius * 0.62, radius, height, sides=7)
        add(mesh, bx, 67.0 - height * 0.5, bz, color_key, layer=10)

    # ---------- SEMAK KIRI ----------
    add_bush(-94.0, -8.0, 14.0, 20.0, "bush_dark")
    add_bush(-98.0, 12.0, 12.0, 16.0, "bush_mid")
    add_bush(-92.0, 28.0, 10.0, 12.0, "bush_light")
    add_bush(-104.0, 24.0, 8.5, 10.0, "bush_mid")

    # ---------- SEMAK DEPAN ----------
    add_bush(-64.0, -76.0, 13.0, 18.0, "bush_dark")
    add_bush(-54.0, -88.0, 9.5, 11.0, "bush_mid")
    add_bush(42.0, -86.0, 13.0, 20.0, "bush_mid")
    add_bush(58.0, -88.0, 11.0, 14.0, "bush_light")
    add_bush(70.0, -82.0, 9.0, 11.0, "bush_mid")

    # ---------- SEMAK KANAN ----------
    add_bush(80.0, 20.0, 14.0, 21.0, "bush_dark")
    add_bush(94.0, 18.0, 12.0, 16.0, "bush_light")
    add_bush(108.0, 14.0, 9.5, 12.0, "bush_mid")

    return parts

# ---------- PENCAHAYAAN DAN BAYANGAN ----------
LIGHT_KEY = np.array([-0.45, -0.75, -0.48])
LIGHT_KEY /= np.linalg.norm(LIGHT_KEY)

LIGHT_FILL = np.array([0.64, -0.35, -0.68])
LIGHT_FILL /= np.linalg.norm(LIGHT_FILL)

LIGHT_SKY = np.array([0.0, -1.0, -0.25])
LIGHT_SKY /= np.linalg.norm(LIGHT_SKY)

VIEW_DIR = np.array([0.0, 0.0, -1.0])

def shade_face(base_color, normal, material="matte"):
    # ---------- PERHITUNGAN CAHAYA ----------
    ndotl1 = max(0.0, float(np.dot(normal, LIGHT_KEY)))
    ndotl2 = max(0.0, float(np.dot(normal, LIGHT_FILL)))
    ndotsky = max(0.0, float(np.dot(normal, LIGHT_SKY)))

    # ---------- CAHAYA DASAR DAN TAMBAHAN ----------
    ambient = 0.70
    diffuse = 0.36 * ndotl1 + 0.24 * ndotl2 + 0.12 * ndotsky

    # ---------- PANTULAN CAHAYA ----------
    specular = 0.0
    if material in ("glass", "roof") and ndotl1 > 0.0:
        half_vec = LIGHT_KEY + VIEW_DIR
        h_len = np.linalg.norm(half_vec)
        if h_len > 1e-6:
            half_vec /= h_len
            if material == "glass":
                specular = (max(0.0, float(np.dot(normal, half_vec))) ** 28.0) * 0.65
            else:
                specular = (max(0.0, float(np.dot(normal, half_vec))) ** 16.0) * 0.20

    # ---------- WARNA AKHIR ----------
    shaded = base_color * (ambient + diffuse) + 255.0 * specular

    return tuple(np.clip(shaded, 0, 255).astype(int))

# ---------- BACKGROUND ----------
def draw_studio_background():
    screen.fill(BG_COLOR)

scene_parts = build_scene()

# ---------- POSISI AWAL KAMERA ----------
cam_yaw = 0.68
cam_pitch = 0.48
cam_zoom = 1.08
auto_rotate = False
dragging = False
last_mouse = (0, 0)

# ---------- MODE TAMPILAN ----------
modes = ["Shaded", "Shaded + Wireframe", "Wireframe"]
mode_idx = 0

font_title = pygame.font.SysFont("segoeui", 19, bold=True)
font_hud = pygame.font.SysFont("segoeui", 15)

clock = pygame.time.Clock()

# ---------- LOOP UTAMA PROGRAM ----------
running = True
while running:
    dt = min(clock.tick(60) / 1000.0, 0.05)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        # ---------- DETEKSI MOUSE ----------
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                dragging = True
                last_mouse = event.pos

        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                dragging = False

        elif event.type == pygame.MOUSEMOTION and dragging:
            mx, my = event.pos
            dx = mx - last_mouse[0]
            dy = my - last_mouse[1]
            last_mouse = (mx, my)
            cam_yaw += dx * 0.008
            cam_pitch = max(0.10, min(1.25, cam_pitch + dy * 0.007))

        elif event.type == pygame.MOUSEWHEEL:
            cam_zoom = max(0.55, min(1.8, cam_zoom + event.y * 0.08))

        # ---------- DETEKSI KEYBOARD ----------
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_m:
                mode_idx = (mode_idx + 1) % len(modes)
            elif event.key == pygame.K_a:
                auto_rotate = not auto_rotate
            elif event.key == pygame.K_r:
                cam_yaw = 0.68
                cam_pitch = 0.48
                cam_zoom = 1.08
                auto_rotate = False
            elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                cam_zoom = min(cam_zoom + 0.1, 1.8)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                cam_zoom = max(cam_zoom - 0.1, 0.55)

    # ---------- DETEKSI TOMBOL PANAH ----------
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]:
        cam_yaw -= 1.6 * dt
    if keys[pygame.K_RIGHT]:
        cam_yaw += 1.6 * dt
    if keys[pygame.K_UP]:
        cam_pitch = max(0.10, cam_pitch - 1.2 * dt)
    if keys[pygame.K_DOWN]:
        cam_pitch = min(1.25, cam_pitch + 1.2 * dt)

    if auto_rotate:
        cam_yaw += 0.45 * dt

    # ---------- JARAK KAMERA ----------
    camera_dist = 640.0 / cam_zoom
    V = (
        translation_3d(0.0, 14.0, 0.0)
        @ rotation_x(cam_pitch)
        @ rotation_y(cam_yaw)
    )

    draw_studio_background()
    current_mode = modes[mode_idx]

    ground_faces = []
    object_faces = []
    
    cam_pos = np.array([0.0, 0.0, -camera_dist])

    # ---------- PENGAMBILAN DATA OBJEK ----------
    for layer, (vertices, faces), model_mat, base_color, material in scene_parts:
        mv = V @ model_mat

        transformed = (mv @ vertices.T).T[:, :3]
        projected, z_shifted = project_points(transformed, fov=740.0, camera_dist=camera_dist)

        z_bias = (layer - 10) * 6.0 if layer > 10 else 0.0

        # ---------- PEMERIKSAAN SETIAP PERMUKAAN ----------
        for face in faces:
            if any(z_shifted[idx] < 5.0 for idx in face):
                continue

            p0 = transformed[face[0]]
            p1 = transformed[face[1]]
            p_last = transformed[face[-1]]

            normal = np.cross(p1 - p0, p_last - p0)
            norm_len = np.linalg.norm(normal)

            if norm_len < 1e-6:
                continue

            normal /= norm_len

            if current_mode != "Wireframe" and float(np.dot(normal, p0 - cam_pos)) >= 0.0:
                continue

            avg_z = float(np.mean(transformed[list(face), 2])) - z_bias

            color = shade_face(base_color, normal, material)
            edge_color = tuple(np.clip(np.array(color) * 0.88, 0, 255).astype(int))

            poly_2d = [(float(projected[idx, 0]), float(projected[idx, 1])) for idx in face]

            # ---------- MENYIMPAN PERMUKAAN SECARA TERPISAH ----------
            if layer < 10:
                ground_faces.append((layer, avg_z, color, edge_color, poly_2d))
            else:
                object_faces.append((layer, avg_z, color, edge_color, poly_2d))

    # ---------- PENGURUTAN PERMUKAAN ----------
    ground_faces.sort(key=lambda item: (item[0], -item[1]))
    object_faces.sort(key=lambda item: item[1], reverse=True)

    # ---------- PENGGAMBARAN OBJEK ----------
    for _, _, color, edge_color, poly_2d in ground_faces + object_faces:
        if current_mode in ("Shaded", "Shaded + Wireframe"):
            pygame.draw.polygon(screen, color, poly_2d)
            pygame.draw.aalines(screen, edge_color, True, poly_2d)

        if current_mode in ("Shaded + Wireframe", "Wireframe"):
            pygame.draw.polygon(screen, WIRE_COLOR, poly_2d, 1)

    # ---------- TEKS JUDUL & INFORMASI ----------
    title = font_title.render(
        f"4. Rumah 3D Minimalis | Mode (M): {current_mode} | Auto-Rotate (A): {'ON' if auto_rotate else 'OFF'}",
        True,
        TEXT_DARK,
    )
    hint = font_hud.render(
        "Drag Mouse / Panah: Putar Kamera | Scroll / +/-: Zoom | M: Mode | A: Auto-Putar | R: Reset",
        True,
        TEXT_MUTED,
    )
    screen.blit(title, (20, 16))
    screen.blit(hint, (20, 42))

    pygame.display.flip()

pygame.quit()

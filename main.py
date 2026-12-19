import heapq
import math
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import messagebox, simpledialog

import customtkinter as ctk
import networkx as nx
from PIL import Image

# ==========================================================
# KONFIGURASI TEMA & WARNA (gampang diubah di sini)
# ==========================================================
BG_DARK = "#181818"
PANEL_BG = "#222222"
CARD_BG = "#2B2B2B"
LIME = "#C8F135"
LIME_HOVER = "#B2DC24"
CANVAS_BG = "#DFDFDF"
TEXT_LIGHT = "#F2F2F2"
TEXT_DARK = "#161616"
TEXT_MUTED = "#A0A0A0"

# Warna status eksplorasi A*
COLOR_CURRENT = "#4F46E5"   # Node yang sedang diekspansi
COLOR_OPEN = "#D97706"      # Open list (kandidat di antrean)
COLOR_CLOSED = "#0D9488"    # Closed list (sudah selesai dicek)
COLOR_DROP = "#DC2626"      # Edge terputus / aksi hapus
COLOR_SPIKE = "#EA580C"     # Edge mengalami lonjakan latency

NODE_RADIUS = 26


def fmt_num(val: float) -> str:
    """Tampilkan angka bulat tanpa .0, atau 1 desimal jika pecahan."""
    return str(int(round(val))) if abs(val - round(val)) < 1e-6 else f"{val:.1f}"


def compute_edge_cost(edge_data: dict, lat_val: float, tx_val: float, bw_val: float) -> float:
    """
    Hitung bobot akhir sebuah edge berdasarkan parameter slider.
    Pada nilai default (Latency=100, Tx Cost=15, Bandwidth=30),
    hasilnya tepat sama dengan base_cost.
    """
    base = edge_data.get("base_cost", 1.0)
    lat_sens = edge_data.get("lat_sens", 1.0)
    tx_sens = edge_data.get("tx_sens", 1.0)

    delta_lat = ((lat_val - 100.0) / 100.0) * 4.0 * lat_sens
    delta_tx = ((tx_val - 15.0) / 15.0) * 3.0 * tx_sens
    delta_bw = ((30.0 - bw_val) / 30.0) * 2.0  # Bandwidth makin besar -> cost turun

    cost = base + delta_lat + delta_tx + delta_bw
    if edge_data.get("spiked", False):
        cost += 25.0  # Penalti lonjakan latency
    return round(max(1.0, cost), 1)


def astar_stepper(G: nx.Graph, start: str, goal: str, cost_fn, heuristic_fn):
    """
    Generator algoritma A* f(n) = g(n) + h(n).
    Menghasilkan (yield) snapshot status + alasan pemilihan node tiap iterasi.
    """
    counter = 0
    h_start = heuristic_fn(start, goal)
    open_heap = [(h_start, counter, 0.0, start)]
    came_from = {}
    g_scores = {node: float("inf") for node in G.nodes()}
    f_scores = {node: float("inf") for node in G.nodes()}
    g_scores[start] = 0.0
    f_scores[start] = h_start
    closed_set = set()
    step = 0

    while open_heap:
        f_curr, _, g_curr, current = heapq.heappop(open_heap)
        if current in closed_set:
            continue

        step += 1
        other_candidates = {}
        for f_val, _, g_val, n_id in open_heap:
            if n_id not in closed_set and n_id != current:
                if n_id not in other_candidates or f_val < other_candidates[n_id]:
                    other_candidates[n_id] = f_val

        closed_set.add(current)
        h_curr = heuristic_fn(current, goal)

        if step == 1:
            reason = f"Mulai dari node asal '{current}' (g=0, h={fmt_num(h_curr)}, f={fmt_num(f_curr)})."
        elif not other_candidates:
            reason = f"Memilih '{current}' (f={fmt_num(f_curr)}) karena satu-satunya kandidat di Open List."
        else:
            sorted_others = sorted(other_candidates.items(), key=lambda x: x[1])
            others_txt = ", ".join(f"{n}(f={fmt_num(fv)})" for n, fv in sorted_others)
            reason = (
                f"Memilih '{current}' karena f={fmt_num(f_curr)} "
                f"(g={fmt_num(g_curr)} + h={fmt_num(h_curr)}) adalah yang terkecil, "
                f"mengalahkan: {others_txt}."
            )

        if current == goal:
            path = [goal]
            while path[-1] in came_from:
                path.append(came_from[path[-1]])
            path.reverse()
            yield {
                "step": step,
                "current": current,
                "open": set(other_candidates.keys()),
                "closed": set(closed_set),
                "g_scores": dict(g_scores),
                "f_scores": dict(f_scores),
                "g": g_curr,
                "h": 0.0,
                "f": g_curr,
                "found": True,
                "path": path,
                "reason": reason + f" Tujuan '{goal}' tercapai!",
                "updates": [],
            }
            return

        updates = []
        for neighbor in G.neighbors(current):
            if neighbor in closed_set:
                continue
            edge_data = G[current][neighbor]
            if not edge_data.get("active", True):
                continue

            edge_w = cost_fn(current, neighbor)
            tentative_g = g_curr + edge_w
            h_next = heuristic_fn(neighbor, goal)
            f_next = tentative_g + h_next

            if tentative_g < g_scores[neighbor]:
                came_from[neighbor] = current
                g_scores[neighbor] = tentative_g
                f_scores[neighbor] = f_next
                counter += 1
                heapq.heappush(open_heap, (f_next, counter, tentative_g, neighbor))
                updates.append(
                    f"  → Cek {neighbor}: g={fmt_num(g_curr)}+{fmt_num(edge_w)}={fmt_num(tentative_g)}, "
                    f"h={fmt_num(h_next)}, f={fmt_num(f_next)} (masuk Open List)"
                )
            else:
                updates.append(
                    f"  → Lewati {neighbor}: jalur baru g={fmt_num(tentative_g)} "
                    f"lebih mahal dari g lama ({fmt_num(g_scores[neighbor])})"
                )

        open_after = {item[3] for item in open_heap if item[3] not in closed_set}
        yield {
            "step": step,
            "current": current,
            "open": open_after,
            "closed": set(closed_set),
            "g_scores": dict(g_scores),
            "f_scores": dict(f_scores),
            "g": g_curr,
            "h": h_curr,
            "f": f_curr,
            "found": False,
            "path": [],
            "reason": reason,
            "updates": updates,
        }


class NetworkPathFinderApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.title("NPF - Network PathFinder (A* Informed Search)")
        self.geometry("1160x720")
        self.minsize(1000, 640)
        self.configure(fg_color=BG_DARK)

        # Referensi gambar logo header agar tidak terhapus garbage collector
        self.header_img = None

        # State graf & interaksi
        self.G = nx.Graph()
        self.current_preset = "Default (KKA)"
        self.mode = "drag"  # "drag" | "add_edge" | "edit_cost" | "delete_node"
        self.drag_node = None
        self.edge_start_node = None
        self.spiked_edge = None
        self.dropped_edge = None

        # State animasi simulasi A* & riwayat untuk tombol Back
        self.steps_list = []   # Semua snapshot hasil generator yang sudah dihitung
        self.step_idx = -1     # Indeks langkah aktif (-1 berarti belum mulai)
        self.sim_running = False
        self.sim_done = False
        self.sim_found = False
        self.timer_id = None
        self.sim_delay_ms = 750
        self.step_count = 0
        self.current_node = None
        self.open_set = set()
        self.closed_set = set()
        self.g_scores = {}
        self.f_scores = {}
        self.final_path = []

        self._build_ui()
        self.load_preset("Default (KKA)")

    # ==========================================================
    # MEMBANGUN ANTARMUKA (UI)
    # ==========================================================
    def _build_ui(self):
        header = ctk.CTkFrame(self, fg_color=LIME, height=54, corner_radius=0)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        logo_path = Path(__file__).resolve().parent / "assets" / "Logo.png"
        if logo_path.exists():
            with Image.open(logo_path) as img:
                pil_img = img.convert("RGBA")
            ratio = 40 / max(1, pil_img.height)
            target_size = (max(1, int(pil_img.width * ratio)), 40)
            self.header_img = ctk.CTkImage(
                light_image=pil_img,
                dark_image=pil_img,
                size=target_size,
            )
            ctk.CTkLabel(
                header,
                image=self.header_img,
                text="",
            ).pack(side="left", padx=(16, 10), pady=7)
        else:
            ctk.CTkLabel(
                header,
                text="◉  NPF",
                font=ctk.CTkFont(size=22, weight="bold"),
                text_color=TEXT_DARK,
            ).pack(side="left", padx=(20, 10))

        ctk.CTkLabel(
            header,
            text="Network PathFinder  |  Simulasi Rute A*",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#2D3319",
        ).pack(side="left")

        body = ctk.CTkFrame(self, fg_color=BG_DARK, corner_radius=0)
        body.pack(fill="both", expand=True, padx=12, pady=12)

        # ---- SIDEBAR KIRI ----
        sidebar = ctk.CTkFrame(body, fg_color=BG_DARK, width=275, corner_radius=0)
        sidebar.pack(side="left", fill="y", padx=(0, 12))
        sidebar.pack_propagate(False)

        ctrl_card = ctk.CTkFrame(sidebar, fg_color=PANEL_BG, corner_radius=12)
        ctrl_card.pack(fill="x", pady=(0, 8))

        ctk.CTkLabel(
            ctrl_card, text="Source Node", text_color=TEXT_LIGHT, font=ctk.CTkFont(size=12, weight="bold")
        ).pack(anchor="w", padx=14, pady=(8, 2))
        self.src_menu = ctk.CTkOptionMenu(
            ctrl_card,
            values=["PC"],
            command=lambda _: self._on_endpoint_change(),
            fg_color=CARD_BG,
            button_color="#3A3A3A",
            button_hover_color="#4A4A4A",
            text_color=TEXT_LIGHT,
            dropdown_fg_color=CARD_BG,
            dropdown_text_color=TEXT_LIGHT,
            height=28,
        )
        self.src_menu.pack(fill="x", padx=14)

        ctk.CTkLabel(
            ctrl_card, text="Destination Node", text_color=TEXT_LIGHT, font=ctk.CTkFont(size=12, weight="bold")
        ).pack(anchor="w", padx=14, pady=(6, 2))
        self.dst_menu = ctk.CTkOptionMenu(
            ctrl_card,
            values=["SRV"],
            command=lambda _: self._on_endpoint_change(),
            fg_color=CARD_BG,
            button_color="#3A3A3A",
            button_hover_color="#4A4A4A",
            text_color=TEXT_LIGHT,
            dropdown_fg_color=CARD_BG,
            dropdown_text_color=TEXT_LIGHT,
            height=28,
        )
        self.dst_menu.pack(fill="x", padx=14)

        btn_row = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        btn_row.pack(fill="x", padx=14, pady=(10, 5))
        btn_row.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            btn_row,
            text="ADD NODE",
            command=self._open_add_node_popup,
            fg_color="transparent",
            border_width=1,
            border_color=LIME,
            text_color=LIME,
            hover_color="#363E1F",
            height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            btn_row,
            text="PRESET",
            command=self._open_preset_popup,
            fg_color="transparent",
            border_width=1,
            border_color=LIME,
            text_color=LIME,
            hover_color="#363E1F",
            height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.btn_add_edge = ctk.CTkButton(
            ctrl_card,
            text="ADD EDGE / PATH",
            command=lambda: self._toggle_mode("add_edge"),
            fg_color="transparent",
            border_width=1,
            border_color=LIME,
            text_color=LIME,
            hover_color="#363E1F",
            height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.btn_add_edge.pack(fill="x", padx=14, pady=(0, 5))

        self.btn_edit_cost = ctk.CTkButton(
            ctrl_card,
            text="EDIT COST",
            command=lambda: self._toggle_mode("edit_cost"),
            fg_color="transparent",
            border_width=1,
            border_color=LIME,
            text_color=LIME,
            hover_color="#363E1F",
            height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.btn_edit_cost.pack(fill="x", padx=14, pady=(0, 5))

        node_btn_row = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        node_btn_row.pack(fill="x", padx=14, pady=(0, 10))
        node_btn_row.grid_columnconfigure((0, 1), weight=1)

        self.btn_delete_node = ctk.CTkButton(
            node_btn_row,
            text="DELETE NODE",
            command=self._toggle_delete_node_mode,
            fg_color="transparent",
            border_width=1,
            border_color=LIME,
            text_color=LIME,
            hover_color="#363E1F",
            height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.btn_delete_node.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_reset_nodes = ctk.CTkButton(
            node_btn_row,
            text="RESET NODE",
            command=self.reset_nodes,
            fg_color="transparent",
            border_width=1,
            border_color=LIME,
            text_color=LIME,
            hover_color="#363E1F",
            height=30,
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.btn_reset_nodes.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        param_card = ctk.CTkFrame(sidebar, fg_color=PANEL_BG, corner_radius=12)
        param_card.pack(fill="x")

        ctk.CTkLabel(
            param_card, text="Network Parameters", text_color=TEXT_LIGHT, font=ctk.CTkFont(size=13, weight="bold")
        ).pack(anchor="w", padx=14, pady=(8, 4))

        self.lbl_lat, self.slider_lat = self._create_slider(param_card, "Latency", 10, 200, 100, "ms")
        self.lbl_tx, self.slider_tx = self._create_slider(param_card, "Transmission Cost", 1, 50, 15, "")
        self.lbl_bw, self.slider_bw = self._create_slider(param_card, "Bandwidth", 5, 100, 30, "Mbps")

        legend = ctk.CTkFrame(sidebar, fg_color=PANEL_BG, corner_radius=12)
        legend.pack(fill="x", pady=(8, 0))
        ctk.CTkLabel(
            legend,
            text="Legenda Status A*",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=TEXT_LIGHT,
        ).pack(anchor="w", padx=14, pady=(8, 3))
        for color, label in [
            (COLOR_CURRENT, "Current — Sedang diekspansi"),
            (COLOR_OPEN, "Open List — Kandidat di antrean"),
            (COLOR_CLOSED, "Closed List — Sudah selesai dicek"),
            (LIME, "Optimal Path — Rute terpilih akhir"),
            (COLOR_SPIKE, "Latency Spike — Bobot +25"),
            (COLOR_DROP, "Connection Drop — Jalur putus"),
        ]:
            row = ctk.CTkFrame(legend, fg_color="transparent")
            row.pack(fill="x", padx=14, pady=1)
            dot = ctk.CTkFrame(row, fg_color=color, width=10, height=10, corner_radius=5)
            dot.pack(side="left", padx=(0, 8))
            ctk.CTkLabel(row, text=label, font=ctk.CTkFont(size=11), text_color=TEXT_MUTED).pack(side="left")
        ctk.CTkFrame(legend, fg_color="transparent", height=6).pack()

        # ---- AREA KANAN ----
        right_area = ctk.CTkFrame(body, fg_color=CANVAS_BG, corner_radius=12)
        right_area.pack(side="right", fill="both", expand=True)

        toolbar = ctk.CTkFrame(right_area, fg_color="transparent", height=42)
        toolbar.pack(fill="x", padx=12, pady=(8, 0))
        toolbar.pack_propagate(False)

        btn_cfg = dict(
            width=36,
            height=30,
            fg_color=PANEL_BG,
            hover_color="#3A3A3A",
            text_color=LIME,
            corner_radius=6,
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        ctk.CTkButton(toolbar, text="▶", command=self.start_simulation, **btn_cfg).pack(side="left", padx=(0, 6))
        ctk.CTkButton(toolbar, text="||", command=self.pause_simulation, **btn_cfg).pack(side="left", padx=(0, 6))
        ctk.CTkButton(toolbar, text="↻", command=self.reset_simulation, **btn_cfg).pack(side="left", padx=(0, 6))
        ctk.CTkButton(toolbar, text="|<", command=self.step_back, **btn_cfg).pack(side="left", padx=(0, 6))
        ctk.CTkButton(toolbar, text=">|", command=self.step_simulation, **btn_cfg).pack(side="left", padx=(0, 12))

        self.lbl_mode_hint = ctk.CTkLabel(
            toolbar,
            text="Mode: Geser node untuk mengatur posisi topologi",
            font=ctk.CTkFont(size=12),
            text_color="#333333",
        )
        self.lbl_mode_hint.pack(side="left")

        self.canvas = tk.Canvas(right_area, bg=CANVAS_BG, highlightthickness=0, width=780, height=370)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=(2, 4))
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_click)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        log_frame = ctk.CTkFrame(right_area, fg_color=PANEL_BG, corner_radius=8)
        log_frame.pack(fill="x", padx=14, pady=(0, 8))

        ctk.CTkLabel(
            log_frame,
            text="Log Keputusan A* (Alasan Pemilihan Node)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=LIME,
        ).pack(anchor="w", padx=10, pady=(6, 2))

        self.txt_log = ctk.CTkTextbox(
            log_frame,
            height=96,
            fg_color=BG_DARK,
            text_color=TEXT_LIGHT,
            font=ctk.CTkFont(family="Consolas", size=11),
            wrap="word",
        )
        self.txt_log.pack(fill="x", padx=10, pady=(0, 8))
        self.txt_log.insert("end", "Tekan ▶ (Play), |< (Back), atau >| (Step) untuk navigasi iterasi...\n")
        self.txt_log.configure(state="disabled")

        bottom_card = ctk.CTkFrame(
            right_area,
            fg_color=LIME,
            border_width=2,
            border_color=TEXT_DARK,
            corner_radius=12,
        )
        bottom_card.pack(fill="x", padx=14, pady=(0, 12))

        res_frame = ctk.CTkFrame(bottom_card, fg_color="transparent")
        res_frame.pack(side="left", fill="both", expand=True, padx=16, pady=8)

        ctk.CTkLabel(
            res_frame, text="Search Results", font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_DARK
        ).pack(anchor="w")
        self.lbl_total_cost = ctk.CTkLabel(
            res_frame, text="Total Cost : -", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_DARK
        )
        self.lbl_total_cost.pack(anchor="w", pady=(2, 0))
        self.lbl_meta = ctk.CTkLabel(
            res_frame,
            text="Heuristic Estimate : -   |   Exploration Steps : 0",
            font=ctk.CTkFont(size=12),
            text_color="#2A2F18",
        )
        self.lbl_meta.pack(anchor="w")
        self.lbl_path = ctk.CTkLabel(
            res_frame, text="Path : -", font=ctk.CTkFont(size=12), text_color="#2A2F18"
        )
        self.lbl_path.pack(anchor="w")

        sim_cond_frame = ctk.CTkFrame(
            bottom_card, fg_color="#DDF777", border_width=1, border_color=TEXT_DARK, corner_radius=8
        )
        sim_cond_frame.pack(side="right", padx=14, pady=8)

        ctk.CTkLabel(
            sim_cond_frame,
            text="Network Condition Simulation",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=TEXT_DARK,
        ).pack(anchor="w", padx=12, pady=(8, 4))

        self.chk_spike = ctk.CTkCheckBox(
            sim_cond_frame,
            text="Simulate latency spike",
            command=self._toggle_latency_spike,
            text_color=TEXT_DARK,
            fg_color=TEXT_DARK,
            hover_color="#3A3A3A",
            checkmark_color=LIME,
            border_color=TEXT_DARK,
            checkbox_width=18,
            checkbox_height=18,
            font=ctk.CTkFont(size=12),
        )
        self.chk_spike.pack(anchor="w", padx=12, pady=2)

        self.chk_drop = ctk.CTkCheckBox(
            sim_cond_frame,
            text="Connection drop",
            command=self._toggle_connection_drop,
            text_color=TEXT_DARK,
            fg_color=TEXT_DARK,
            hover_color="#3A3A3A",
            checkmark_color=LIME,
            border_color=TEXT_DARK,
            checkbox_width=18,
            checkbox_height=18,
            font=ctk.CTkFont(size=12),
        )
        self.chk_drop.pack(anchor="w", padx=12, pady=(2, 8))

    def _create_slider(self, parent, title, vmin, vmax, default, unit):
        head = ctk.CTkFrame(parent, fg_color="transparent")
        head.pack(fill="x", padx=14)
        ctk.CTkLabel(head, text=title, font=ctk.CTkFont(size=11), text_color=TEXT_LIGHT).pack(side="left")
        suffix = f" {unit}" if unit else ""
        val_lbl = ctk.CTkLabel(
            head, text=f"{default}{suffix}", font=ctk.CTkFont(size=11, weight="bold"), text_color=LIME
        )
        val_lbl.pack(side="right")

        slider = ctk.CTkSlider(
            parent,
            from_=vmin,
            to=vmax,
            number_of_steps=vmax - vmin,
            fg_color="#3D3D3D",
            progress_color=LIME,
            button_color=LIME,
            button_hover_color=LIME_HOVER,
            command=lambda val, l=val_lbl, s=suffix: self._on_param_change(l, s, val),
        )
        slider.set(default)
        slider.pack(fill="x", padx=14, pady=(2, 8))
        return val_lbl, slider

    # ==========================================================
    # LOGIKA BOBOT, HEURISTIK & PRESET TOPOLOGI
    # ==========================================================
    def get_edge_cost(self, u, v):
        return compute_edge_cost(
            self.G[u][v],
            self.slider_lat.get(),
            self.slider_tx.get(),
            self.slider_bw.get(),
        )

    def heuristic(self, u, v):
        x1, y1 = self.G.nodes[u]["pos"]
        x2, y2 = self.G.nodes[v]["pos"]
        return round(math.hypot(x2 - x1, y2 - y1) / 25.0, 1)

    def _is_reachable(self, src, dst):
        if src not in self.G or dst not in self.G:
            return False
        visited = {src}
        q = deque([src])
        while q:
            curr = q.popleft()
            if curr == dst:
                return True
            for nb in self.G.neighbors(curr):
                if nb not in visited and self.G[curr][nb].get("active", True):
                    visited.add(nb)
                    q.append(nb)
        return False

    def _find_quick_path(self):
        src, dst = self.src_menu.get(), self.dst_menu.get()
        if src not in self.G or dst not in self.G:
            return []
        for state in astar_stepper(self.G, src, dst, self.get_edge_cost, self.heuristic):
            if state["found"]:
                return state["path"]
        return []

    def load_preset(self, preset_name: str):
        self.pause_simulation()
        self.current_preset = preset_name
        self._set_mode("drag")
        self.chk_spike.deselect()
        self.chk_drop.deselect()
        self.spiked_edge = None
        self.dropped_edge = None
        self.G.clear()

        w = self.canvas.winfo_width() if self.canvas.winfo_width() > 100 else 780
        h = self.canvas.winfo_height() if self.canvas.winfo_height() > 100 else 370

        def px(rx, ry):
            return (round(rx * w), round(ry * h))

        if preset_name == "Default (KKA)":
            nodes = [
                ("PC", "client", px(0.12, 0.48)),
                ("R1", "router", px(0.32, 0.22)),
                ("R2", "router", px(0.32, 0.72)),
                ("R3", "router", px(0.54, 0.22)),
                ("R4", "router", px(0.54, 0.72)),
                ("SW", "switch", px(0.72, 0.48)),
                ("SRV", "server", px(0.88, 0.48)),
            ]
            for nid, ntype, pos in nodes:
                self.G.add_node(nid, type=ntype, pos=pos)

            edges = [
                ("PC", "R1", 10, 0.4, 1.0),
                ("PC", "R2", 12, 1.8, 1.0),
                ("R1", "R2", 14, 1.0, 1.0),
                ("R1", "R3", 20, 0.4, 1.0),
                ("R2", "R4", 10, 1.8, 1.0),
                ("R3", "SW", 9, 0.4, 1.0),
                ("R4", "SW", 10, 1.8, 1.0),
                ("SW", "SRV", 7, 1.0, 1.0),
            ]
            for u, v, cost, lat_s, tx_s in edges:
                self.G.add_edge(u, v, base_cost=cost, lat_sens=lat_s, tx_sens=tx_s, active=True, spiked=False)

        elif preset_name == "Star":
            H = nx.star_graph(4)
            names = {0: "SW", 1: "PC1", 2: "R1", 3: "SRV", 4: "PC2"}
            types = {0: "switch", 1: "client", 2: "router", 3: "server", 4: "client"}
            coords = {0: px(0.50, 0.48), 1: px(0.20, 0.26), 2: px(0.50, 0.16), 3: px(0.80, 0.48), 4: px(0.20, 0.72)}
            for i in H.nodes():
                self.G.add_node(names[i], type=types[i], pos=coords[i])
            for idx, (u, v) in enumerate(H.edges()):
                self.G.add_edge(names[u], names[v], base_cost=6 + idx * 2, lat_sens=1.0, tx_sens=1.0, active=True, spiked=False)

        elif preset_name == "Mesh":
            H = nx.complete_graph(5)
            names = {0: "PC", 1: "R1", 2: "R2", 3: "SRV", 4: "SW"}
            types = {0: "client", 1: "router", 2: "router", 3: "server", 4: "switch"}
            for i in H.nodes():
                angle = math.pi + (2 * math.pi * i / 5)
                x = round(w * (0.50 + 0.30 * math.cos(angle)))
                y = round(h * (0.48 + 0.32 * math.sin(angle)))
                self.G.add_node(names[i], type=types[i], pos=(x, y))
            for idx, (u, v) in enumerate(H.edges()):
                self.G.add_edge(
                    names[u], names[v], base_cost=5 + (idx * 3) % 14, lat_sens=0.6 + (idx % 3) * 0.5,
                    tx_sens=1.0, active=True, spiked=False
                )

        elif preset_name == "Tree":
            H = nx.balanced_tree(2, 2)
            names = {0: "SRV", 1: "R1", 2: "R2", 3: "PC1", 4: "SW1", 5: "SW2", 6: "PC2"}
            types = {0: "server", 1: "router", 2: "router", 3: "client", 4: "switch", 5: "switch", 6: "client"}
            coords = {
                0: px(0.50, 0.16),
                1: px(0.28, 0.46),
                2: px(0.72, 0.46),
                3: px(0.14, 0.78),
                4: px(0.39, 0.78),
                5: px(0.61, 0.78),
                6: px(0.86, 0.78),
            }
            for i in H.nodes():
                self.G.add_node(names[i], type=types[i], pos=coords[i])
            for idx, (u, v) in enumerate(H.edges()):
                self.G.add_edge(names[u], names[v], base_cost=5 + idx * 2, lat_sens=1.0, tx_sens=1.0, active=True, spiked=False)

        elif preset_name == "Ring":
            H = nx.cycle_graph(5)
            names = {0: "PC", 1: "R1", 2: "R2", 3: "SRV", 4: "SW"}
            types = {0: "client", 1: "router", 2: "router", 3: "server", 4: "switch"}
            costs = [6, 8, 12, 7, 9]
            for i in H.nodes():
                angle = math.pi + (2 * math.pi * i / 5)
                x = round(w * (0.50 + 0.30 * math.cos(angle)))
                y = round(h * (0.48 + 0.32 * math.sin(angle)))
                self.G.add_node(names[i], type=types[i], pos=(x, y))
            for idx, (u, v) in enumerate(H.edges()):
                self.G.add_edge(
                    names[u], names[v], base_cost=costs[idx], lat_sens=0.5 if idx < 2 else 1.5,
                    tx_sens=1.0, active=True, spiked=False
                )

        self._refresh_dropdowns()
        self.reset_simulation()

    def _refresh_dropdowns(self):
        nodes = list(self.G.nodes())
        if not nodes:
            self.src_menu.configure(values=["-"])
            self.dst_menu.configure(values=["-"])
            self.src_menu.set("-")
            self.dst_menu.set("-")
            return
        old_src = self.src_menu.get()
        old_dst = self.dst_menu.get()
        self.src_menu.configure(values=nodes)
        self.dst_menu.configure(values=nodes)

        default_src = "PC" if "PC" in nodes else ("PC1" if "PC1" in nodes else nodes[0])
        default_dst = "SRV" if "SRV" in nodes else nodes[-1]
        self.src_menu.set(old_src if old_src in nodes else default_src)
        self.dst_menu.set(old_dst if old_dst in nodes else default_dst)

    def delete_node(self, nid: str):
        """Hapus satu node beserta semua edge yang terhubung padanya."""
        if nid not in self.G:
            return
        if self.spiked_edge and nid in self.spiked_edge:
            self.spiked_edge = None
            self.chk_spike.deselect()
        if self.dropped_edge and nid in self.dropped_edge:
            self.dropped_edge = None
            self.chk_drop.deselect()
        if self.edge_start_node == nid:
            self.edge_start_node = None
        if self.drag_node == nid:
            self.drag_node = None

        self.G.remove_node(nid)
        self._refresh_dropdowns()
        self.reset_simulation()

    def reset_nodes(self):
        """Kosongkan seluruh node dan jalur sehingga kanvas bersih."""
        if not self.G.nodes():
            messagebox.showinfo("Info", "Kanvas sudah kosong.", parent=self)
            return
        if messagebox.askyesno(
            "Reset Node",
            "Hapus semua node dan jalur sehingga kanvas menjadi kosong?",
            parent=self,
        ):
            self.pause_simulation()
            self._set_mode("drag")
            self.chk_spike.deselect()
            self.chk_drop.deselect()
            self.spiked_edge = None
            self.dropped_edge = None
            self.G.clear()
            self._refresh_dropdowns()
            self.reset_simulation()

    # ==========================================================
    # KONTROL SIMULASI A* (PLAY, PAUSE, RESET, BACK, STEP)
    # ==========================================================
    def _ensure_steps_computed(self):
        if self.steps_list:
            return True
        src, dst = self.src_menu.get(), self.dst_menu.get()
        if src not in self.G or dst not in self.G:
            messagebox.showwarning("Node tidak valid", "Pilih Source dan Destination yang tersedia.")
            return False
        self.steps_list = list(astar_stepper(self.G, src, dst, self.get_edge_cost, self.heuristic))
        self.step_idx = -1
        self.sim_done = False
        self.sim_found = False
        return True

    def _apply_step_index(self, idx: int):
        """Terapkan tampilan graf, label hasil, dan log keputusan untuk indeks langkah tertentu."""
        self.step_idx = idx

        # Belum mulai / kembali ke sebelum Iterasi 1
        if idx < 0:
            self.step_count = 0
            self.current_node = None
            self.open_set.clear()
            self.closed_set.clear()
            self.g_scores.clear()
            self.f_scores.clear()
            self.final_path.clear()
            self.sim_done = False
            self.sim_found = False

            self.lbl_total_cost.configure(text="Total Cost : -")
            self.lbl_meta.configure(text="Heuristic Estimate : -   |   Exploration Steps : 0")
            self.lbl_path.configure(text="Path : -")

            self.txt_log.configure(state="normal")
            self.txt_log.delete("1.0", "end")
            self.txt_log.insert("end", "Simulasi siap. Tekan ▶ atau >| untuk mulai...\n")
            self.txt_log.configure(state="disabled")
            self.draw_graph()
            return

        state = self.steps_list[idx]
        self.step_count = state["step"]
        self.current_node = state["current"]
        self.open_set = state["open"]
        self.closed_set = state["closed"]
        self.g_scores = state["g_scores"]
        self.f_scores = state["f_scores"]

        # Bangun ulang log dari Iterasi 1 sampai indeks aktif
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        for i in range(idx + 1):
            st = self.steps_list[i]
            self.txt_log.insert("end", f"[Iterasi {st['step']}] {st['reason']}\n")
            for line in st.get("updates", []):
                self.txt_log.insert("end", line + "\n")
        self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

        if state["found"]:
            self.sim_done = True
            self.sim_found = True
            self.final_path = state["path"]
            self.lbl_total_cost.configure(text=f"Total Cost : {fmt_num(state['g'])}")
            self.lbl_meta.configure(
                text=f"Heuristic Estimate : 0   |   Exploration Steps : {self.step_count} steps / nodes"
            )
            self.lbl_path.configure(text=f"Path : {' → '.join(self.final_path)}")
        else:
            self.sim_done = False
            self.sim_found = False
            self.final_path = []
            self.lbl_total_cost.configure(text=f"Sedang mencari... (g={fmt_num(state['g'])})")
            self.lbl_meta.configure(
                text=f"Heuristic Estimate : {fmt_num(state['h'])}   |   Exploration Steps : {self.step_count} steps"
            )
            self.lbl_path.configure(text=f"Mengekspansi node : {state['current']}")

        self.draw_graph()

    def start_simulation(self):
        if self.sim_done:
            self.reset_simulation()
        if not self._ensure_steps_computed():
            return
        self.sim_running = True
        self._schedule_step()

    def pause_simulation(self):
        self.sim_running = False
        if self.timer_id is not None:
            self.after_cancel(self.timer_id)
            self.timer_id = None

    def step_simulation(self):
        self.pause_simulation()
        if self.sim_done:
            return
        if not self._ensure_steps_computed():
            return
        self._execute_one_step()

    def step_back(self):
        """Mundur satu iterasi ke belakang."""
        self.pause_simulation()
        if not self.steps_list or self.step_idx < 0:
            return
        self._apply_step_index(self.step_idx - 1)

    def reset_simulation(self):
        self.pause_simulation()
        self.steps_list.clear()
        self._apply_step_index(-1)

    def _schedule_step(self):
        if not self.sim_running:
            return
        keep_going = self._execute_one_step()
        if keep_going and self.sim_running:
            self.timer_id = self.after(self.sim_delay_ms, self._schedule_step)

    def _execute_one_step(self) -> bool:
        next_idx = self.step_idx + 1
        if next_idx >= len(self.steps_list):
            self.sim_running = False
            self.sim_done = True
            if not self.sim_found:
                self.lbl_total_cost.configure(text="Total Cost : Jalur tidak ditemukan")
                self.lbl_meta.configure(
                    text=f"Heuristic Estimate : -   |   Exploration Steps : {self.step_count} steps"
                )
                self.lbl_path.configure(text="Path : Tidak ada koneksi aktif menuju tujuan")
                self.txt_log.configure(state="normal")
                self.txt_log.insert("end", "[Selesai] Tidak ada jalur aktif yang menghubungkan asal ke tujuan.\n")
                self.txt_log.see("end")
                self.txt_log.configure(state="disabled")
            self.draw_graph()
            return False

        self._apply_step_index(next_idx)
        if self.sim_done:
            self.sim_running = False
            return False
        return True

    # ==========================================================
    # SIMULASI KONDISI JARINGAN & SLIDER
    # ==========================================================
    def _on_param_change(self, label_widget, suffix, val):
        label_widget.configure(text=f"{int(round(val))}{suffix}")
        self.reset_simulation()

    def _on_endpoint_change(self):
        self.reset_simulation()

    def _pick_demo_edge(self, avoid_edge=None):
        src, dst = self.src_menu.get(), self.dst_menu.get()
        path = self._find_quick_path()
        if len(path) < 2:
            return None
        edges = list(zip(path, path[1:]))

        def is_avoid(u, v):
            return avoid_edge is not None and frozenset((u, v)) == frozenset(avoid_edge)

        for u, v in edges:
            if is_avoid(u, v):
                continue
            self.G[u][v]["active"] = False
            alt_exists = self._is_reachable(src, dst)
            self.G[u][v]["active"] = True
            if alt_exists:
                return (u, v)
        for u, v in edges:
            if not is_avoid(u, v):
                return (u, v)
        return edges[0]

    def _toggle_latency_spike(self):
        if bool(self.chk_spike.get()):
            edge = self._pick_demo_edge(avoid_edge=self.dropped_edge)
            if edge and self.G.has_edge(*edge):
                self.spiked_edge = edge
                self.G[edge[0]][edge[1]]["spiked"] = True
        else:
            if self.spiked_edge and self.G.has_edge(*self.spiked_edge):
                self.G[self.spiked_edge[0]][self.spiked_edge[1]]["spiked"] = False
            self.spiked_edge = None
        self.reset_simulation()

    def _toggle_connection_drop(self):
        if bool(self.chk_drop.get()):
            edge = self._pick_demo_edge(avoid_edge=self.spiked_edge)
            if edge and self.G.has_edge(*edge):
                self.dropped_edge = edge
                self.G[edge[0]][edge[1]]["active"] = False
        else:
            if self.dropped_edge and self.G.has_edge(*self.dropped_edge):
                self.G[self.dropped_edge[0]][self.dropped_edge[1]]["active"] = True
            self.dropped_edge = None
        self.reset_simulation()

    # ==========================================================
    # MODAL ADD NODE & PRESET
    # ==========================================================
    def _open_add_node_popup(self):
        win = ctk.CTkToplevel(self)
        win.title("Add Node")
        win.geometry("260x265")
        win.resizable(False, False)
        win.configure(fg_color=PANEL_BG)
        win.transient(self)
        win.grab_set()

        ctk.CTkLabel(win, text="Nama Node (opsional):", text_color=TEXT_LIGHT, font=ctk.CTkFont(size=12)).pack(
            pady=(14, 4)
        )
        name_entry = ctk.CTkEntry(win, fg_color=CARD_BG, border_color=LIME, text_color=TEXT_LIGHT)
        name_entry.pack(fill="x", padx=20, pady=(0, 10))

        ctk.CTkLabel(win, text="Pilih Tipe Perangkat:", text_color=TEXT_LIGHT, font=ctk.CTkFont(size=12)).pack(
            pady=(0, 6)
        )

        def add_and_close(ntype, prefix):
            name = name_entry.get().strip()
            if not name:
                idx = 1
                while f"{prefix}{idx}" in self.G:
                    idx += 1
                name = f"{prefix}{idx}"
            elif name in self.G:
                messagebox.showwarning("Nama sudah ada", f"Node '{name}' sudah digunakan.", parent=win)
                return

            w = self.canvas.winfo_width() if self.canvas.winfo_width() > 100 else 780
            h = self.canvas.winfo_height() if self.canvas.winfo_height() > 100 else 370
            offset = (len(self.G.nodes()) % 5 - 2) * 28
            self.G.add_node(name, type=ntype, pos=(w // 2 + offset, h // 2 + offset))
            self._refresh_dropdowns()
            self.reset_simulation()
            win.destroy()

        for label, ntype, prefix in [
            ("Client / PC", "client", "PC"),
            ("Server", "server", "SRV"),
            ("Switch", "switch", "SW"),
            ("Router", "router", "R"),
        ]:
            ctk.CTkButton(
                win,
                text=label,
                command=lambda t=ntype, p=prefix: add_and_close(t, p),
                fg_color=CARD_BG,
                hover_color="#3B4220",
                border_width=1,
                border_color=LIME,
                text_color=LIME,
                height=30,
            ).pack(fill="x", padx=20, pady=3)

    def _open_preset_popup(self):
        win = ctk.CTkToplevel(self)
        win.title("Pilih Preset Topologi")
        win.geometry("240x250")
        win.resizable(False, False)
        win.configure(fg_color=PANEL_BG)
        win.transient(self)
        win.grab_set()

        ctk.CTkLabel(
            win, text="Preset Topologi Jaringan", text_color=TEXT_LIGHT, font=ctk.CTkFont(size=13, weight="bold")
        ).pack(pady=(14, 10))

        for preset in ["Default (KKA)", "Star", "Mesh", "Tree", "Ring"]:
            ctk.CTkButton(
                win,
                text=preset,
                command=lambda p=preset: (self.load_preset(p), win.destroy()),
                fg_color=CARD_BG,
                hover_color="#3B4220",
                border_width=1,
                border_color=LIME,
                text_color=LIME,
                height=32,
            ).pack(fill="x", padx=20, pady=4)

    # ==========================================================
    # INTERAKSI KANVAS (DRAG, ADD EDGE, EDIT COST, DELETE NODE)
    # ==========================================================
    def _set_mode(self, target_mode: str):
        self.edge_start_node = None
        self.drag_node = None
        self.mode = target_mode

        self.btn_add_edge.configure(
            fg_color=LIME if self.mode == "add_edge" else "transparent",
            text_color=TEXT_DARK if self.mode == "add_edge" else LIME,
        )
        self.btn_edit_cost.configure(
            fg_color=LIME if self.mode == "edit_cost" else "transparent",
            text_color=TEXT_DARK if self.mode == "edit_cost" else LIME,
        )
        self.btn_delete_node.configure(
            fg_color=LIME if self.mode == "delete_node" else "transparent",
            text_color=TEXT_DARK if self.mode == "delete_node" else LIME,
        )
        hints = {
            "drag": "Mode: Geser node untuk mengatur posisi topologi",
            "add_edge": "Mode ADD EDGE: Klik node pertama, lalu klik node kedua",
            "edit_cost": "Mode EDIT COST: Klik kotak angka bobot di tengah garis",
            "delete_node": "Mode DELETE NODE: Klik node yang ingin dihapus",
        }
        self.lbl_mode_hint.configure(text=hints[self.mode])

    def _toggle_mode(self, target_mode: str):
        new_mode = "drag" if self.mode == target_mode else target_mode
        self._set_mode(new_mode)
        self.draw_graph()

    def _toggle_delete_node_mode(self):
        if self.mode != "delete_node" and not self.G.nodes():
            messagebox.showinfo("Info", "Tidak ada node untuk dihapus.", parent=self)
            return
        self._toggle_mode("delete_node")

    def _find_node_at(self, x, y):
        for nid, data in self.G.nodes(data=True):
            nx_, ny_ = data["pos"]
            if math.hypot(x - nx_, y - ny_) <= NODE_RADIUS + 8:
                return nid
        return None

    def _find_edge_badge_at(self, x, y):
        for u, v in self.G.edges():
            x1, y1 = self.G.nodes[u]["pos"]
            x2, y2 = self.G.nodes[v]["pos"]
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if math.hypot(x - mx, y - my) <= 24:
                return (u, v)
        return None

    def _on_canvas_click(self, event):
        if self.mode == "edit_cost":
            edge = self._find_edge_badge_at(event.x, event.y)
            if edge:
                u, v = edge
                curr = self.G[u][v]["base_cost"]
                new_cost = simpledialog.askfloat(
                    "Edit Cost",
                    f"Masukkan base cost baru untuk jalur {u} ↔ {v}:",
                    initialvalue=curr,
                    minvalue=1.0,
                    parent=self,
                )
                if new_cost is not None:
                    self.G[u][v]["base_cost"] = round(new_cost, 1)
                    self.reset_simulation()
                self._toggle_mode("drag")
            return

        clicked_node = self._find_node_at(event.x, event.y)

        if self.mode == "delete_node":
            if clicked_node is not None:
                if messagebox.askyesno(
                    "Hapus Node",
                    f"Hapus node '{clicked_node}' beserta semua jalur yang terhubung?",
                    parent=self,
                ):
                    self.delete_node(clicked_node)
                    self._set_mode("drag")
            return

        if self.mode == "add_edge":
            if clicked_node is None:
                self.edge_start_node = None
                self.draw_graph()
                return
            if self.edge_start_node is None:
                self.edge_start_node = clicked_node
                self.lbl_mode_hint.configure(text=f"Mode ADD EDGE: Pilih node tujuan dari {clicked_node}")
                self.draw_graph()
            elif clicked_node != self.edge_start_node:
                u, v = self.edge_start_node, clicked_node
                init_val = self.G[u][v]["base_cost"] if self.G.has_edge(u, v) else 10.0
                cost = simpledialog.askfloat(
                    "Biaya Jalur (Edge Cost)",
                    f"Masukkan base cost untuk {u} ↔ {v}:",
                    initialvalue=init_val,
                    minvalue=1.0,
                    parent=self,
                )
                if cost is not None:
                    self.G.add_edge(u, v, base_cost=round(cost, 1), lat_sens=1.0, tx_sens=1.0, active=True, spiked=False)
                    self.reset_simulation()
                self._toggle_mode("drag")
            return

        self.drag_node = clicked_node

    def _on_canvas_drag(self, event):
        if self.mode != "drag" or self.drag_node is None:
            return
        w = self.canvas.winfo_width() if self.canvas.winfo_width() > 100 else 780
        h = self.canvas.winfo_height() if self.canvas.winfo_height() > 100 else 370
        x = max(45, min(w - 45, event.x))
        y = max(45, min(h - 58, event.y))
        self.G.nodes[self.drag_node]["pos"] = (x, y)
        self.draw_graph()

    def _on_canvas_release(self, _event):
        if self.drag_node is not None and (self.sim_done or self.step_count > 0):
            self.reset_simulation()
        self.drag_node = None

    # ==========================================================
    # RENDERING KANVAS (GARIS, BADGE BOBOT, & IKON VEKTOR)
    # ==========================================================
    def draw_graph(self):
        c = self.canvas
        c.delete("all")

        path_edges = {frozenset((a, b)) for a, b in zip(self.final_path, self.final_path[1:])}
        dst = self.dst_menu.get()

        for u, v, data in self.G.edges(data=True):
            x1, y1 = self.G.nodes[u]["pos"]
            x2, y2 = self.G.nodes[v]["pos"]
            active = data.get("active", True)
            spiked = data.get("spiked", False)
            in_path = frozenset((u, v)) in path_edges

            if not active:
                c.create_line(x1, y1, x2, y2, fill=COLOR_DROP, width=3, dash=(7, 5))
            elif in_path:
                c.create_line(x1, y1, x2, y2, fill=TEXT_DARK, width=8)
                c.create_line(x1, y1, x2, y2, fill=LIME, width=4)
            elif spiked:
                c.create_line(x1, y1, x2, y2, fill=COLOR_SPIKE, width=4)
            else:
                c.create_line(x1, y1, x2, y2, fill="#2A2A2A", width=3)

            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            label = "DROP" if not active else f"{fmt_num(self.get_edge_cost(u, v))}{'!' if spiked else ''}"
            outline_col = COLOR_DROP if not active else (COLOR_SPIKE if spiked else LIME)
            txt_col = "#FFFFFF" if not active else (COLOR_SPIKE if spiked else LIME)

            bw = max(18, len(label) * 5 + 8)
            bh = 13
            c.create_rectangle(mx - bw, my - bh, mx + bw, my + bh, fill=PANEL_BG, outline=outline_col, width=2)
            c.create_text(mx, my, text=label, fill=txt_col, font=("Arial", 9, "bold"))

        for nid, data in self.G.nodes(data=True):
            x, y = data["pos"]
            ntype = data.get("type", "router")

            ring_color = None
            if nid == self.current_node:
                ring_color = COLOR_CURRENT
            elif nid in self.closed_set:
                ring_color = COLOR_CLOSED
            elif nid in self.open_set:
                ring_color = COLOR_OPEN
            elif nid == self.edge_start_node:
                ring_color = "#EAB308"

            if ring_color:
                c.create_oval(x - 32, y - 32, x + 32, y + 32, fill="", outline=ring_color, width=5)

            self._draw_device_icon(x, y, ntype, LIME)

            c.create_text(x, y + 34, text=nid, fill=TEXT_DARK, font=("Arial", 10, "bold"))
            h_val = fmt_num(self.heuristic(nid, dst)) if dst in self.G else "-"
            if nid in self.f_scores and self.f_scores[nid] < float("inf"):
                score_txt = f"h={h_val} | f={fmt_num(self.f_scores[nid])}"
            else:
                score_txt = f"h={h_val}"
            c.create_text(x, y + 47, text=score_txt, fill="#444444", font=("Arial", 8))

    def _draw_device_icon(self, x, y, ntype, fill_col):
        c = self.canvas
        if ntype == "client":
            c.create_rectangle(x - 20, y - 16, x + 20, y + 9, fill=fill_col, outline=TEXT_DARK, width=2)
            c.create_rectangle(x - 15, y - 12, x + 15, y + 4, fill=TEXT_DARK, outline=TEXT_DARK)
            c.create_polygon(x - 8, y + 9, x + 8, y + 9, x + 16, y + 19, x - 16, y + 19, fill=fill_col, outline=TEXT_DARK, width=2)
        elif ntype == "server":
            c.create_rectangle(x - 14, y - 22, x + 14, y + 20, fill=fill_col, outline=TEXT_DARK, width=2)
            for dy in (-14, -5, 4):
                c.create_line(x - 9, y + dy, x + 9, y + dy, fill=TEXT_DARK, width=2)
            c.create_oval(x - 7, y + 11, x - 3, y + 15, fill=TEXT_DARK, outline=TEXT_DARK)
            c.create_oval(x + 2, y + 11, x + 6, y + 15, fill=TEXT_DARK, outline=TEXT_DARK)
        elif ntype == "switch":
            c.create_rectangle(x - 22, y - 11, x + 22, y + 11, fill=fill_col, outline=TEXT_DARK, width=2)
            for px_ in (-14, -7, 0, 7, 14):
                c.create_rectangle(x + px_ - 2, y + 1, x + px_ + 2, y + 6, fill=TEXT_DARK, outline=TEXT_DARK)
            c.create_line(x - 12, y - 5, x + 12, y - 5, fill=TEXT_DARK, width=2, arrow=tk.BOTH)
        else:
            c.create_rectangle(x - 20, y - 2, x + 20, y + 12, fill=fill_col, outline=TEXT_DARK, width=2)
            c.create_oval(x - 20, y + 4, x + 20, y + 19, fill=fill_col, outline=TEXT_DARK, width=2)
            c.create_oval(x - 20, y - 12, x + 20, y + 5, fill=fill_col, outline=TEXT_DARK, width=2)
            c.create_line(x - 10, y - 7, x + 10, y, fill=TEXT_DARK, width=2, arrow=tk.BOTH)
            c.create_line(x - 10, y, x + 10, y - 7, fill=TEXT_DARK, width=2, arrow=tk.BOTH)


if __name__ == "__main__":
    app = NetworkPathFinderApp()
    app.mainloop()
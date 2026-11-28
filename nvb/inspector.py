"""Read-only Gesamtansicht des dynamischen NVB-Graphen mit Tkinter."""

from __future__ import annotations

import math
import os
import queue
import signal
import subprocess
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

from .brain import NVBBrain
from .benchmark import suite_choices
from .material import MaterialArchive
from .model import VirtualNeuron
from .nvb_format import inspect_brain_counts
from .paging import NeuralPageStore, PageFormatError


CATEGORY_ORDER = (
    "Erfahrungen",
    "Wörter",
    "Sequenzen",
    "Aufträge",
    "Prozeduren",
    "Dialog",
    "Ergebnisse",
    "Sinne",
    "Semantik",
    "Erzeugt",
    "Sonstige",
)

CATEGORY_COLORS = {
    "Erfahrungen": "#f97316",
    "Wörter": "#38bdf8",
    "Sequenzen": "#818cf8",
    "Aufträge": "#f59e0b",
    "Prozeduren": "#e879f9",
    "Dialog": "#4ade80",
    "Ergebnisse": "#fb7185",
    "Sinne": "#2dd4bf",
    "Semantik": "#facc15",
    "Erzeugt": "#94a3b8",
    "Sonstige": "#cbd5e1",
}


@dataclass(frozen=True, slots=True)
class InspectorSnapshot:
    brain: NVBBrain
    paged_neurons_loaded: int


def neuron_category(neuron: VirtualNeuron) -> str:
    labels = neuron.labels
    if "experience" in labels:
        return "Erfahrungen"
    if "task_episode" in labels:
        return "Aufträge"
    if "procedure" in labels:
        return "Prozeduren"
    if "dialogue_intent" in labels:
        return "Dialog"
    if "outcome" in labels:
        return "Ergebnisse"
    if "sensation" in labels:
        return "Sinne"
    if "sequence" in labels:
        return "Sequenzen"
    if "word" in labels:
        return "Wörter"
    if "semantic" in labels:
        return "Semantik"
    if "generated" in labels:
        return "Erzeugt"
    return "Sonstige"


def load_complete_snapshot(
    state_path: str | Path,
    archive_path: str | Path | None = None,
    pages_path: str | Path | None = None,
) -> InspectorSnapshot:
    """Lädt aktiv gespeicherte und ausgelagerte Neuronen nur in eine Kopie."""

    brain = NVBBrain.load(state_path)
    loaded = 0
    if archive_path is None or pages_path is None:
        return InspectorSnapshot(brain, loaded)
    archive_file = Path(archive_path)
    pages_file = Path(pages_path)
    if not archive_file.exists() or not pages_file.exists():
        return InspectorSnapshot(brain, loaded)
    archive = MaterialArchive(archive_file)
    pages = NeuralPageStore(pages_file, archive.fingerprint)
    try:
        for unit_id in pages.unit_ids():
            before = len(brain.neurons)
            pages.load_episode(brain, unit_id)
            loaded += int(len(brain.neurons) > before)
    except PageFormatError as error:
        # Die UI darf beispielsweise einen reinen MiniGrid-Zustand anzeigen,
        # obwohl im Projektordner noch Sprachseiten liegen. Diese Seiten
        # verweisen dann absichtlich auf Wortknoten, die in diesem Graphen
        # nicht existieren. Bei genau diesem Kompatibilitaetsfall verwenden
        # wir wieder den unveraenderten Zustand statt eines Teil-Mischgraphen.
        if "nicht aktiven Randknoten" not in str(error):
            raise
        return InspectorSnapshot(NVBBrain.load(state_path), 0)
    return InspectorSnapshot(brain, loaded)


def build_category_layout(
    brain: NVBBrain,
    *,
    center: tuple[float, float] = (1800.0, 1800.0),
) -> dict[str, tuple[float, float]]:
    """Ordnet jeden Knoten deterministisch in sichtbaren Typ-Clustern an."""

    groups: dict[str, list[str]] = {name: [] for name in CATEGORY_ORDER}
    for neuron_id, neuron in brain.neurons.items():
        groups[neuron_category(neuron)].append(neuron_id)
    active = [name for name in CATEGORY_ORDER if groups[name]]
    if not active:
        return {}
    result: dict[str, tuple[float, float]] = {}
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    orbit = 1050.0 if len(active) > 1 else 0.0
    for group_index, category in enumerate(active):
        group_angle = -math.pi / 2.0 + 2.0 * math.pi * group_index / len(active)
        group_x = center[0] + orbit * math.cos(group_angle)
        group_y = center[1] + orbit * math.sin(group_angle)
        for index, neuron_id in enumerate(sorted(groups[category])):
            if index == 0:
                x, y = group_x, group_y
            else:
                radius = 24.0 * math.sqrt(index)
                angle = index * golden_angle
                x = group_x + radius * math.cos(angle)
                y = group_y + radius * math.sin(angle)
            result[neuron_id] = (x, y)
    return result


class NVBInspector:
    def __init__(
        self,
        root: tk.Tk,
        state_path: str | Path,
        archive_path: str | Path | None = None,
        pages_path: str | Path | None = None,
    ) -> None:
        self.root = root
        self.state_path = Path(state_path)
        self.archive_path = Path(archive_path) if archive_path is not None else None
        self.pages_path = Path(pages_path) if pages_path is not None else None
        self.total_neurons, self.total_connections = inspect_brain_counts(
            self.state_path
        )
        self.snapshot = InspectorSnapshot(NVBBrain(), 0)
        self.brain = self.snapshot.brain
        self.lazy_overview = True
        self.positions: dict[str, tuple[float, float]] = {}
        self.node_items: dict[str, int] = {}
        self.selected_id: str | None = None
        self.search_hits: set[str] = set()
        self.last_signature = self._file_signature()
        self._benchmark_process: subprocess.Popen[str] | None = None
        self._benchmark_queue: queue.Queue[tuple[str, str | int]] = queue.Queue()
        self._benchmark_state_target: Path | None = None
        self._benchmark_successes = 0
        self._benchmark_failures = 0
        self._benchmark_level_stats: dict[str, list[int]] = {}

        root.title("NVB – Neuronen-Gesamtansicht")
        root.geometry("1500x900")
        root.minsize(980, 620)
        self._configure_style()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self._draw_graph(fit=True)
        # Panedwindow und Notebook handeln ihre endgültigen Breiten erst nach
        # dem ersten sichtbaren Layout aus. Ein zweiter Fit verhindert, dass
        # der Graph anhand der anfänglichen 1-Pixel-/Minimalbreite schrumpft.
        self.root.after(400, self.fit_all)
        self.root.after(2000, self._poll_files)

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Treeview", rowheight=22)

    def _build_ui(self) -> None:
        toolbar = ttk.Frame(self.root, padding=(8, 6))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Neu laden", command=self.refresh).pack(side="left")
        ttk.Button(toolbar, text="Übersicht", command=self._show_overview).pack(
            side="left", padx=(6, 0)
        )
        ttk.Button(toolbar, text="Alles einpassen", command=self.fit_all).pack(
            side="left", padx=(6, 12)
        )
        ttk.Label(toolbar, text="Neuron suchen:").pack(side="left")
        self.search_var = tk.StringVar()
        search = ttk.Entry(toolbar, textvariable=self.search_var, width=34)
        search.pack(side="left", padx=6)
        search.bind("<Return>", self._search)
        ttk.Button(toolbar, text="Suchen", command=self._search).pack(side="left")
        self.edges_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            toolbar,
            text="lokale Verbindungen",
            variable=self.edges_var,
            command=lambda: self._draw_graph(fit=True),
        ).pack(side="left", padx=12)
        self.auto_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(toolbar, text="automatisch aktualisieren", variable=self.auto_var).pack(
            side="left"
        )
        self.summary_var = tk.StringVar()
        ttk.Label(toolbar, textvariable=self.summary_var).pack(side="right")

        pane = ttk.Panedwindow(self.root, orient="horizontal")
        pane.pack(fill="both", expand=True)

        graph_frame = ttk.Frame(pane)
        pane.add(graph_frame, weight=4)
        self.canvas = tk.Canvas(
            graph_frame,
            background="#0f172a",
            highlightthickness=0,
            xscrollincrement=1,
            yscrollincrement=1,
        )
        x_scroll = ttk.Scrollbar(graph_frame, orient="horizontal", command=self.canvas.xview)
        y_scroll = ttk.Scrollbar(graph_frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        graph_frame.rowconfigure(0, weight=1)
        graph_frame.columnconfigure(0, weight=1)

        self.canvas.bind("<MouseWheel>", self._zoom)
        self.canvas.bind("<Button-4>", lambda event: self._zoom(event, 1.15))
        self.canvas.bind("<Button-5>", lambda event: self._zoom(event, 1 / 1.15))
        for button in (2, 3):
            self.canvas.bind(f"<ButtonPress-{button}>", self._pan_start)
            self.canvas.bind(f"<B{button}-Motion>", self._pan_move)

        details = ttk.Frame(pane, padding=(6, 0, 8, 6))
        pane.add(details, weight=2)
        self.selected_var = tk.StringVar(value="Kein Neuron ausgewählt")
        ttk.Label(details, textvariable=self.selected_var, font=("TkDefaultFont", 11, "bold")).pack(
            fill="x", pady=(4, 6)
        )
        notebook = ttk.Notebook(details)
        notebook.pack(fill="both", expand=True)

        state_tab = ttk.Frame(notebook)
        notebook.add(state_tab, text="Zustand")
        self.state_text = tk.Text(state_tab, wrap="none", font=("TkFixedFont", 10))
        self.state_text.pack(fill="both", expand=True)
        self.state_text.configure(state="disabled")

        connections_tab = ttk.Frame(notebook)
        notebook.add(connections_tab, text="Verbindungen")
        self.connection_tree = ttk.Treeview(
            connections_tab,
            columns=("richtung", "partner", "gewicht", "delay", "nutzen", "alter"),
            show="headings",
        )
        for name, title, width in (
            ("richtung", "Richtung", 72),
            ("partner", "Partner", 250),
            ("gewicht", "Gewicht", 76),
            ("delay", "Delay", 52),
            ("nutzen", "Nutzen", 70),
            ("alter", "Alter", 58),
        ):
            self.connection_tree.heading(name, text=title)
            self.connection_tree.column(name, width=width, anchor="w")
        connection_scroll = ttk.Scrollbar(
            connections_tab, orient="vertical", command=self.connection_tree.yview
        )
        self.connection_tree.configure(yscrollcommand=connection_scroll.set)
        self.connection_tree.pack(side="left", fill="both", expand=True)
        connection_scroll.pack(side="right", fill="y")

        memory_tab = ttk.Frame(notebook)
        notebook.add(memory_tab, text="Aktivitätsgedächtnis")
        self.memory_tree = ttk.Treeview(
            memory_tab,
            columns=("tick", "eingang", "vorhersage", "überraschung", "aktiv", "ausgang", "energie"),
            show="headings",
        )
        for name, title in (
            ("tick", "Tick"),
            ("eingang", "Eingang"),
            ("vorhersage", "Vorhersage"),
            ("überraschung", "Überraschung"),
            ("aktiv", "Aktivierung"),
            ("ausgang", "Ausgang"),
            ("energie", "Energie"),
        ):
            self.memory_tree.heading(name, text=title)
            self.memory_tree.column(name, width=86, anchor="e")
        memory_scroll = ttk.Scrollbar(
            memory_tab, orient="vertical", command=self.memory_tree.yview
        )
        self.memory_tree.configure(yscrollcommand=memory_scroll.set)
        self.memory_tree.pack(side="left", fill="both", expand=True)
        memory_scroll.pack(side="right", fill="y")

        test_tab = ttk.Frame(notebook, padding=8)
        notebook.add(test_tab, text="MiniGrid-Test")
        self._build_test_panel(test_tab)

        legend = ttk.Frame(self.root, padding=(8, 4))
        legend.pack(fill="x")
        for category in CATEGORY_ORDER:
            tk.Label(
                legend,
                text=f"● {category}",
                foreground=CATEGORY_COLORS[category],
                background=self.root.cget("background"),
            ).pack(side="left", padx=(0, 10))
        ttk.Label(legend, text="Mausrad: Zoom  ·  rechte/mittlere Taste: Verschieben").pack(
            side="right"
        )

    def _build_test_panel(self, parent: ttk.Frame) -> None:
        choices = suite_choices()
        self._suite_by_title = {title: suite_id for suite_id, title in choices}
        form = ttk.Frame(parent)
        form.pack(fill="x")

        ttk.Label(form, text="Testsuite").grid(row=0, column=0, sticky="w", pady=2)
        self.test_suite_var = tk.StringVar(value=choices[0][1])
        ttk.Combobox(
            form,
            textvariable=self.test_suite_var,
            values=tuple(title for _, title in choices),
            state="readonly",
            width=37,
        ).grid(row=0, column=1, columnspan=3, sticky="ew", pady=2)

        ttk.Label(form, text="Modelldatei").grid(row=1, column=0, sticky="w", pady=2)
        self.test_state_var = tk.StringVar(value=str(self.state_path.resolve()))
        ttk.Entry(form, textvariable=self.test_state_var).grid(
            row=1, column=1, columnspan=3, sticky="ew", pady=2
        )
        ttk.Label(form, text="Logdatei").grid(row=2, column=0, sticky="w", pady=2)
        self.test_log_var = tk.StringVar(
            value=str(self.state_path.resolve().with_suffix(".nvblog"))
        )
        ttk.Entry(form, textvariable=self.test_log_var).grid(
            row=2, column=1, columnspan=3, sticky="ew", pady=2
        )

        self.test_episodes_var = tk.StringVar(value="30")
        self.test_evaluations_var = tk.StringVar(value="5")
        self.test_seed_var = tk.StringVar(value="71")
        fields = (
            ("Training", self.test_episodes_var, 3, 0),
            ("Prüfungen", self.test_evaluations_var, 3, 2),
            ("Start-Seed", self.test_seed_var, 4, 0),
        )
        for title, variable, row, column in fields:
            ttk.Label(form, text=title).grid(row=row, column=column, sticky="w", pady=2)
            ttk.Entry(form, textvariable=variable, width=10).grid(
                row=row, column=column + 1, sticky="ew", pady=2, padx=(3, 8)
            )

        self.test_render_var = tk.BooleanVar(value=False)
        self.test_delay_var = tk.StringVar(value="0.20")
        ttk.Checkbutton(
            form, text="Welt sichtbar", variable=self.test_render_var
        ).grid(row=4, column=2, sticky="w", pady=3)
        ttk.Label(form, text="Pause/Aktion").grid(row=5, column=0, sticky="w")
        ttk.Entry(form, textvariable=self.test_delay_var, width=10).grid(
            row=5, column=1, sticky="ew", pady=2
        )
        ttk.Label(
            form,
            text="Schritte: automatisch durch die jeweilige Welt begrenzt",
        ).grid(row=5, column=2, columnspan=2, sticky="w", padx=(8, 0))
        self.test_until_mastered_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            form,
            text="Dauerlernen bis höchste Stufe sicher beherrscht (oder Stoppen)",
            variable=self.test_until_mastered_var,
        ).grid(row=6, column=0, columnspan=4, sticky="w", pady=(5, 2))
        self.test_speed_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            form,
            text="Schnellmodus (ohne Weltfenster/Pause, gebündelte NVB-Ticks)",
            variable=self.test_speed_var,
        ).grid(row=7, column=0, columnspan=4, sticky="w", pady=(2, 4))
        form.columnconfigure(1, weight=1)
        form.columnconfigure(3, weight=1)

        buttons = ttk.Frame(parent)
        buttons.pack(fill="x", pady=(7, 5))
        self.test_start_button = ttk.Button(
            buttons, text="Test starten", command=self._start_benchmark
        )
        self.test_start_button.pack(side="left")
        self.test_stop_button = ttk.Button(
            buttons, text="Stoppen", command=self._stop_benchmark, state="disabled"
        )
        self.test_stop_button.pack(side="left", padx=6)
        self.test_progress_var = tk.StringVar(value="Bereit")
        ttk.Label(buttons, textvariable=self.test_progress_var).pack(side="right")

        self.test_rate_var = tk.StringVar(
            value="Live: Erfolge 0 · Fehlschläge 0 · Erfolgsrate 0,0 % · Fehlerrate 0,0 %"
        )
        ttk.Label(parent, textvariable=self.test_rate_var).pack(fill="x", pady=(0, 5))

        log_frame = ttk.Frame(parent)
        log_frame.pack(fill="both", expand=True)
        self.test_log_text = tk.Text(
            log_frame, wrap="word", font=("TkFixedFont", 9), height=18
        )
        test_scroll = ttk.Scrollbar(
            log_frame, orient="vertical", command=self.test_log_text.yview
        )
        self.test_log_text.configure(yscrollcommand=test_scroll.set, state="disabled")
        self.test_log_text.pack(side="left", fill="both", expand=True)
        test_scroll.pack(side="right", fill="y")

    def _start_benchmark(self) -> None:
        if self._benchmark_process is not None:
            return
        try:
            episodes = int(self.test_episodes_var.get())
            evaluations = int(self.test_evaluations_var.get())
            seed = int(self.test_seed_var.get())
            delay = float(self.test_delay_var.get())
            if min(episodes, evaluations) <= 0 or delay < 0.0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Ungültige Testwerte",
                "Training und Prüfungen müssen positiv sein; die Pause darf nicht negativ sein.",
            )
            return
        suite_id = self._suite_by_title.get(self.test_suite_var.get())
        if suite_id is None:
            messagebox.showerror("Testsuite fehlt", "Bitte eine gültige Testsuite wählen.")
            return
        project_root = Path(__file__).resolve().parent.parent
        state = Path(self.test_state_var.get()).expanduser()
        log = Path(self.test_log_var.get()).expanduser()
        if not state.is_absolute():
            state = project_root / state
        if not log.is_absolute():
            log = project_root / log
        python = project_root / ".venv" / "bin" / "python"
        executable = str(python if python.exists() else Path(sys.executable))
        command = [
            executable,
            str(project_root / "main.py"),
            "benchmark",
            "--suite",
            suite_id,
            "--state",
            str(state),
            "--log",
            str(log),
            "--episodes",
            str(episodes),
            "--evaluations",
            str(evaluations),
            "--seed",
            str(seed),
            "--render-delay",
            str(delay),
        ]
        if self.test_render_var.get():
            command.append("--render")
        if self.test_until_mastered_var.get():
            command.append("--until-mastered")
        if self.test_speed_var.get():
            command.append("--speed-mode")
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        try:
            process = subprocess.Popen(
                command,
                cwd=project_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=environment,
            )
        except OSError as error:
            messagebox.showerror("Test konnte nicht starten", str(error))
            return
        self._benchmark_process = process
        self._benchmark_state_target = state
        self._benchmark_successes = 0
        self._benchmark_failures = 0
        self._benchmark_level_stats = {}
        self._update_live_rates()
        self.test_start_button.configure(state="disabled")
        self.test_stop_button.configure(state="normal")
        self.test_progress_var.set("Test läuft …")
        self._append_test_log(
            f"\n--- Start: {self.test_suite_var.get()} ---\n"
            f"Modus: {'Dauerlernen bis beherrscht' if self.test_until_mastered_var.get() else f'{episodes} Trainingsfolgen'}\n"
            f"Schnellmodus: {'an' if self.test_speed_var.get() else 'aus'}\n"
            f"Log: {log}\n"
        )
        threading.Thread(
            target=self._read_benchmark_output,
            args=(process,),
            daemon=True,
        ).start()
        self.root.after(100, self._drain_benchmark_output)

    def _read_benchmark_output(self, process: subprocess.Popen[str]) -> None:
        if process.stdout is not None:
            for line in process.stdout:
                self._benchmark_queue.put(("line", line))
        self._benchmark_queue.put(("done", process.wait()))

    def _drain_benchmark_output(self) -> None:
        finished: int | None = None
        while True:
            try:
                kind, value = self._benchmark_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "line":
                line = str(value)
                self._append_test_log(line)
                if line.startswith("EPISODE"):
                    fields = {
                        part.split("=", 1)[0].strip(): part.split("=", 1)[1].strip()
                        for part in line.split("|")
                        if "=" in part
                    }
                    self.test_progress_var.set(
                        f"{fields.get('phase', 'Test')}: {fields.get('progress', '?')} · "
                        f"Erfolg {fields.get('success', '?')} · {fields.get('size', '?')}"
                    )
                    if fields.get("phase") == "training":
                        level = fields.get("curriculum", "?")
                        level_stats = self._benchmark_level_stats.setdefault(
                            level, [0, 0]
                        )
                        if fields.get("success") == "1":
                            self._benchmark_successes += 1
                            level_stats[0] += 1
                        else:
                            self._benchmark_failures += 1
                            level_stats[1] += 1
                        self._update_live_rates(level)
                elif line.startswith("SUMMARY"):
                    self.test_progress_var.set("Auswertung abgeschlossen")
                elif line.startswith("CURRICULUM"):
                    fields = {
                        part.split("=", 1)[0].strip(): part.split("=", 1)[1].strip()
                        for part in line.split("|")
                        if "=" in part
                    }
                    focus = fields.get("focus", "")
                    action = fields.get("action", "")
                    if action in {"promote", "fallback"}:
                        status = (
                            f"Lernstufe {fields.get('from', '?')} → "
                            f"{fields.get('to', '?')}"
                        )
                    elif action == "mastered":
                        status = "Gesamte Suite sicher beherrscht"
                    else:
                        status = f"Lernstufe {fields.get('level', '?')}"
                    if focus:
                        status += f" · {focus}"
                    self.test_progress_var.set(status)
            else:
                finished = int(value)
        if finished is None and self._benchmark_process is not None:
            self.root.after(100, self._drain_benchmark_output)
            return
        if finished is not None:
            self._benchmark_process = None
            self.test_start_button.configure(state="normal")
            self.test_stop_button.configure(state="disabled")
            self._append_test_log(f"--- Prozess beendet (Code {finished}) ---\n")
            if finished == 0:
                self.test_progress_var.set("Fertig – Modell und Log gespeichert")
                target = self._benchmark_state_target
                if target is not None and target.exists():
                    self.state_path = target
                    self.archive_path = None
                    self.pages_path = None
                    self.refresh()
            else:
                self.test_progress_var.set(f"Fehler – Prozesscode {finished}")

    def _update_live_rates(self, level: str | None = None) -> None:
        total = self._benchmark_successes + self._benchmark_failures
        success_rate = 100.0 * self._benchmark_successes / total if total else 0.0
        failure_rate = 100.0 * self._benchmark_failures / total if total else 0.0
        text = (
            f"Live gesamt: Erfolge {self._benchmark_successes} · "
            f"Fehlschläge {self._benchmark_failures} · "
            f"Erfolgsrate {success_rate:.1f} % · Fehlerrate {failure_rate:.1f} %"
        )
        if level is not None:
            successes, failures = self._benchmark_level_stats[level]
            level_total = successes + failures
            level_rate = 100.0 * successes / level_total if level_total else 0.0
            text += f"  |  Stufe {level}: {successes}/{level_total} ({level_rate:.1f} %)"
        self.test_rate_var.set(text.replace(".", ","))

    def _append_test_log(self, text: str) -> None:
        self.test_log_text.configure(state="normal")
        self.test_log_text.insert("end", text)
        self.test_log_text.see("end")
        self.test_log_text.configure(state="disabled")

    def _stop_benchmark(self) -> None:
        process = self._benchmark_process
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            self.test_progress_var.set("Speichert und stoppt …")

    def _close(self) -> None:
        process = self._benchmark_process
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
        self.root.destroy()

    def _draw_graph(self, *, fit: bool) -> None:
        if self.lazy_overview:
            self._draw_overview(fit=fit)
            return
        old_selected = self.selected_id
        self.canvas.delete("all")
        self.node_items.clear()
        self.positions = build_category_layout(self.brain)
        groups: dict[str, list[str]] = {name: [] for name in CATEGORY_ORDER}
        for neuron_id, neuron in self.brain.neurons.items():
            groups[neuron_category(neuron)].append(neuron_id)

        if self.edges_var.get():
            for connection in self.brain.connections.values():
                source = self.positions.get(connection.source)
                target = self.positions.get(connection.target)
                if source is None or target is None:
                    continue
                color = "#334155" if connection.weight >= 0.0 else "#512b46"
                width = min(2.2, 0.35 + 0.45 * abs(connection.weight))
                self.canvas.create_line(
                    source[0], source[1], target[0], target[1],
                    fill=color, width=width, tags=("graph", "edge")
                )

        counts = {category: len(ids) for category, ids in groups.items() if ids}
        for category, ids in groups.items():
            if not ids:
                continue
            xs = [self.positions[neuron_id][0] for neuron_id in ids]
            ys = [self.positions[neuron_id][1] for neuron_id in ids]
            self.canvas.create_text(
                sum(xs) / len(xs),
                min(ys) - 48,
                text=f"{category} ({len(ids)})",
                fill=CATEGORY_COLORS[category],
                font=("TkDefaultFont", 16, "bold"),
                tags=("graph", "category"),
            )

        for neuron_id in sorted(self.brain.neurons):
            neuron = self.brain.neurons[neuron_id]
            x, y = self.positions[neuron_id]
            category = neuron_category(neuron)
            radius = 5.0 + min(
                5.0,
                2.5 * abs(neuron.state.output) + 1.8 * abs(neuron.state.surprise),
            )
            outline = "#f8fafc" if abs(neuron.state.output) >= 0.2 else "#172033"
            item = self.canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                fill=CATEGORY_COLORS[category],
                outline=outline,
                width=1.0,
                tags=("graph", "node"),
            )
            self.node_items[neuron_id] = item
            self.canvas.tag_bind(
                item, "<Button-1>", lambda event, value=neuron_id: self.select_neuron(value)
            )
            self.canvas.tag_bind(
                item,
                "<Enter>",
                lambda event, value=neuron_id: self.summary_var.set(value),
            )
            self.canvas.tag_bind(item, "<Leave>", lambda event: self._set_summary())

        self._apply_highlights()
        self._set_summary(counts)
        self.canvas.configure(scrollregion=self._padded_bbox())
        if fit:
            self.root.after(200, self.fit_all)
        if old_selected in self.brain.neurons:
            self.select_neuron(old_selected)

    def _draw_overview(self, *, fit: bool) -> None:
        self.canvas.delete("all")
        self.node_items.clear()
        self.positions = {}
        self.canvas.create_text(
            900,
            650,
            text=f"{self.total_neurons:,}".replace(",", "."),
            fill="#f97316",
            font=("TkDefaultFont", 58, "bold"),
            tags=("graph", "summary"),
        )
        self.canvas.create_text(
            900,
            735,
            text="Neuronen im NVB-Zustand",
            fill="#e2e8f0",
            font=("TkDefaultFont", 20),
            tags=("graph", "summary"),
        )
        self.canvas.create_text(
            900,
            900,
            text=f"{self.total_connections:,}".replace(",", "."),
            fill="#38bdf8",
            font=("TkDefaultFont", 58, "bold"),
            tags=("graph", "summary"),
        )
        self.canvas.create_text(
            900,
            985,
            text="Verbindungen im NVB-Zustand",
            fill="#e2e8f0",
            font=("TkDefaultFont", 20),
            tags=("graph", "summary"),
        )
        self.canvas.create_text(
            900,
            1135,
            text="Neuron suchen: Erst dann wird seine lokale Nachbarschaft geladen.",
            fill="#94a3b8",
            font=("TkDefaultFont", 15),
            tags=("graph", "summary"),
        )
        self._set_summary()
        self.canvas.configure(scrollregion=self._padded_bbox())
        if fit:
            self.root.after(100, self.fit_all)

    def _show_overview(self) -> None:
        self.snapshot = InspectorSnapshot(NVBBrain(), 0)
        self.brain = self.snapshot.brain
        self.lazy_overview = True
        self.selected_id = None
        self.search_hits.clear()
        self.selected_var.set("Kein Neuron ausgewählt")
        self._draw_graph(fit=True)

    def _set_summary(self, counts: dict[str, int] | None = None) -> None:
        self.summary_var.set(
            f"{self.total_neurons} Neuronen  ·  "
            f"{self.total_connections} Verbindungen  ·  "
            f"lokal geladen: {len(self.brain.neurons)}"
        )

    def select_neuron(self, neuron_id: str) -> None:
        if neuron_id not in self.brain.neurons:
            return
        self.selected_id = neuron_id
        self._apply_highlights()
        neuron = self.brain.neurons[neuron_id]
        self.selected_var.set(f"{neuron_id}  [{neuron_category(neuron)}]")
        state_lines = ["ZUSTAND"]
        for name in neuron.state.__dataclass_fields__:
            value = getattr(neuron.state, name)
            state_lines.append(f"{name:24} {_format_value(value)}")
        state_lines.extend(("", "DYNAMIK"))
        for name in neuron.dynamics.__dataclass_fields__:
            state_lines.append(f"{name:24} {_format_value(getattr(neuron.dynamics, name))}")
        state_lines.extend(
            (
                "",
                "METADATEN",
                f"memory_capacity          {neuron.memory_capacity}",
                f"memory_frames            {len(neuron.memory)}",
                "labels                   " + ", ".join(sorted(neuron.labels)),
            )
        )
        self.state_text.configure(state="normal")
        self.state_text.delete("1.0", "end")
        self.state_text.insert("1.0", "\n".join(state_lines))
        self.state_text.configure(state="disabled")

        self.connection_tree.delete(*self.connection_tree.get_children())
        connections = []
        for connection in self.brain.connections.values():
            if connection.source == neuron_id:
                connections.append(("ausgehend", connection.target, connection))
            elif connection.target == neuron_id:
                connections.append(("eingehend", connection.source, connection))
        connections.sort(key=lambda item: (-abs(item[2].weight), item[0], item[1]))
        for direction, partner, connection in connections:
            self.connection_tree.insert(
                "",
                "end",
                values=(
                    direction,
                    partner,
                    f"{connection.weight:.6f}",
                    connection.delay,
                    f"{connection.utility:.6f}",
                    connection.age,
                ),
            )

        self.memory_tree.delete(*self.memory_tree.get_children())
        for frame in reversed(neuron.memory):
            self.memory_tree.insert(
                "",
                "end",
                values=(
                    frame.tick,
                    f"{frame.received:.6f}",
                    f"{frame.predicted:.6f}",
                    f"{frame.surprise:.6f}",
                    f"{frame.activation:.6f}",
                    f"{frame.output:.6f}",
                    f"{frame.energy:.6f}",
                ),
            )

    def _apply_highlights(self) -> None:
        for neuron_id, item in self.node_items.items():
            if neuron_id == self.selected_id:
                self.canvas.itemconfigure(item, outline="#ffffff", width=4)
            elif neuron_id in self.search_hits:
                self.canvas.itemconfigure(item, outline="#fde047", width=3)
            else:
                neuron = self.brain.neurons[neuron_id]
                outline = "#f8fafc" if abs(neuron.state.output) >= 0.2 else "#172033"
                self.canvas.itemconfigure(item, outline=outline, width=1)

    def _search(self, event=None) -> None:
        query = self.search_var.get().strip().lower()
        if not query:
            return
        if self.lazy_overview or not any(
            query in neuron_id.lower() for neuron_id in self.brain.neurons
        ):
            self._load_local_neuron(query)
            return
        self.search_hits = {
            neuron_id
            for neuron_id in self.brain.neurons
            if query and query in neuron_id.lower()
        }
        self._apply_highlights()
        if self.search_hits:
            first = sorted(self.search_hits)[0]
            self.select_neuron(first)
            self._center_on(first)

    def _load_local_neuron(self, query: str) -> None:
        self.summary_var.set("Lade ausgewähltes Neuron …")
        self.root.update_idletasks()
        try:
            complete = load_complete_snapshot(
                self.state_path, self.archive_path, self.pages_path
            )
        except Exception as error:
            messagebox.showerror("Neuron konnte nicht geladen werden", str(error))
            self._set_summary()
            return
        matches = sorted(
            neuron_id
            for neuron_id in complete.brain.neurons
            if query in neuron_id.lower()
        )
        if not matches:
            self.summary_var.set(f"Kein Neuron für {query!r} gefunden")
            return
        selected = matches[0]
        direct = [
            connection
            for connection in complete.brain.connections.values()
            if connection.source == selected or connection.target == selected
        ]
        direct.sort(key=lambda connection: -abs(connection.weight))
        direct = direct[:120]
        neuron_ids = {selected}
        for connection in direct:
            neuron_ids.add(connection.source)
            neuron_ids.add(connection.target)

        local = NVBBrain(complete.brain.config)
        local.tick = complete.brain.tick
        local.neurons = {
            neuron_id: complete.brain.neurons[neuron_id]
            for neuron_id in neuron_ids
        }
        local.connections = {
            connection.key: connection for connection in direct
        }
        self.snapshot = InspectorSnapshot(local, complete.paged_neurons_loaded)
        self.brain = local
        self.lazy_overview = False
        self.selected_id = None
        self.search_hits = {selected}
        self._draw_graph(fit=True)
        self.select_neuron(selected)
        self.root.after(220, lambda: self._center_on(selected))

    def _center_on(self, neuron_id: str) -> None:
        item = self.node_items.get(neuron_id)
        bbox = self.canvas.bbox(item) if item is not None else None
        region = self.canvas.bbox("all")
        if bbox is None or region is None:
            return
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        region_width = max(1.0, region[2] - region[0])
        region_height = max(1.0, region[3] - region[1])
        self.canvas.xview_moveto(max(0.0, (center_x - self.canvas.winfo_width() / 2 - region[0]) / region_width))
        self.canvas.yview_moveto(max(0.0, (center_y - self.canvas.winfo_height() / 2 - region[1]) / region_height))

    def fit_all(self) -> None:
        self.root.update_idletasks()
        bbox = self.canvas.bbox("all")
        if bbox is None:
            return
        width = max(1, self.canvas.winfo_width() - 40)
        height = max(1, self.canvas.winfo_height() - 40)
        graph_width = max(1.0, bbox[2] - bbox[0])
        graph_height = max(1.0, bbox[3] - bbox[1])
        factor = min(width / graph_width, height / graph_height)
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        self.canvas.scale("graph", center_x, center_y, factor, factor)
        self.canvas.configure(scrollregion=self._padded_bbox())
        self.canvas.xview_moveto(0.0)
        self.canvas.yview_moveto(0.0)

    def _zoom(self, event, explicit_factor: float | None = None) -> None:
        if explicit_factor is not None:
            factor = explicit_factor
        else:
            factor = 1.15 if event.delta > 0 else 1 / 1.15
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        self.canvas.scale("graph", x, y, factor, factor)
        self.canvas.configure(scrollregion=self._padded_bbox())

    def _pan_start(self, event) -> None:
        self.canvas.scan_mark(event.x, event.y)

    def _pan_move(self, event) -> None:
        self.canvas.scan_dragto(event.x, event.y, gain=1)

    def _padded_bbox(self) -> tuple[int, int, int, int]:
        bbox = self.canvas.bbox("all") or (0, 0, 1, 1)
        return bbox[0] - 40, bbox[1] - 40, bbox[2] + 40, bbox[3] + 40

    def refresh(self) -> None:
        try:
            total_neurons, total_connections = inspect_brain_counts(
                self.state_path
            )
        except Exception as error:
            messagebox.showerror("NVB konnte nicht geladen werden", str(error))
            return
        self.total_neurons = total_neurons
        self.total_connections = total_connections
        self.snapshot = InspectorSnapshot(NVBBrain(), 0)
        self.brain = self.snapshot.brain
        self.lazy_overview = True
        self.selected_id = None
        self.search_hits.clear()
        self.last_signature = self._file_signature()
        self._draw_graph(fit=True)

    def _file_signature(self) -> tuple[int, ...]:
        paths = (self.state_path, self.archive_path, self.pages_path)
        return tuple(
            path.stat().st_mtime_ns if path is not None and path.exists() else 0
            for path in paths
        )

    def _poll_files(self) -> None:
        signature = self._file_signature()
        if self.auto_var.get() and signature != self.last_signature:
            self.refresh()
        self.root.after(2000, self._poll_files)


def _format_value(value: int | float) -> str:
    return f"{value:.9f}" if isinstance(value, float) else str(value)


def launch_inspector(
    state_path: str | Path,
    archive_path: str | Path | None = None,
    pages_path: str | Path | None = None,
) -> None:
    root = tk.Tk()
    NVBInspector(root, state_path, archive_path, pages_path)
    root.mainloop()

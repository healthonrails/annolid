"""Interactive Active-Learning Behavior Workbench & Unsupervised Motif Explorer dialog.

Pure Qt (``QPainter`` + ``QTableWidget``) + pure-NumPy backend (zero eager ``matplotlib``,
``pandas``, or ``sklearn`` imports) delivering:

1. **Unsupervised Motif Explorer**:
   - Interactive 2D PCA motif scatter plot (click points/motifs to highlight and inspect).
   - Ranked motif summary & exemplar bouts table (double-click to jump canvas to frame).
   - Live Neuro Behavior Ontology (NBO) autocomplete for renaming discovered motifs and
     promoting them directly into an Annolid/BORIS events CSV.
2. **A-SOiD / SimBA Explainable Active-Learning Triage Deck**:
   - Trains ``ExplainableBehaviorClassifier`` on tracking features + seed behavior events
     with strict ``source_group`` / contiguous-temporal-block CV.
   - Displays CV Accuracy / Macro-F1, per-behavior feature importance, uncertain bout
     queue, local per-frame feature attributions ("Why this prediction?"), and rapid
     relabel actions with dialog-scoped ``Qt.WidgetWithChildrenShortcut`` hotkeys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from annolid.behavior.active_motif_workbench import (
    ActiveClassifierReport,
    MotifDiscoveryReport,
    SpatiotemporalFeatureTable,
    UncertainBoutCandidate,
    discover_behavioral_motifs,
    discover_motifs_from_embeddings,
    extract_spatiotemporal_features,
    promote_motifs_to_events_csv,
    query_uncertain_bouts,
    suggest_nbo_terms,
    train_active_behavior_classifier,
)
from annolid.behavior.event_utils import read_parsed_event_rows
from annolid.behavior.time_budget import extract_behavior_intervals
from annolid.utils.atomic_io import atomic_write_text

__all__ = [
    "MotifScatterCanvas",
    "MotifMontageCanvas",
    "ActiveBehaviorMotifDialog",
]

_MOTIF_COLORS: Tuple[str, ...] = (
    "#2563eb",
    "#16a34a",
    "#ea580c",
    "#9333ea",
    "#0891b2",
    "#dc2626",
    "#ca8a04",
    "#db2777",
    "#4f46e5",
    "#0d9488",
)


class MotifScatterCanvas(QtWidgets.QWidget):
    """Lightweight ``QPainter`` 2D PCA motif embedding scatter plot."""

    motifClicked = QtCore.Signal(str, int)  # motif_id, frame_index

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 220)
        self._coords: Optional[np.ndarray] = None
        self._motifs: List[str] = []
        self._frames: Optional[np.ndarray] = None
        self._label_order: List[str] = []
        self._selected_motif: Optional[str] = None
        self._screen_pts: List[Tuple[float, float, str, int]] = []

    def set_embedding(
        self,
        coords_2d: np.ndarray,
        frame_motifs: Sequence[str],
        frames: np.ndarray,
        motif_labels: Sequence[str],
    ) -> None:
        self._coords = np.asarray(coords_2d, dtype=np.float64)
        self._motifs = list(frame_motifs)
        self._frames = np.asarray(frames, dtype=np.int64)
        self._label_order = list(motif_labels)
        self._selected_motif = None
        self.update()

    def set_selected_motif(self, motif_id: Optional[str]) -> None:
        self._selected_motif = motif_id
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QtGui.QColor("#0f172a"))
        painter.setPen(QtGui.QPen(QtGui.QColor("#334155"), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        if self._coords is None or self._coords.shape[0] == 0 or self._frames is None:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                rect,
                QtCore.Qt.AlignCenter,
                "Load a tracking CSV and click 'Discover Motifs' to visualize 2D PCA behavior clusters.",
            )
            return

        pad = 24
        w = max(40, rect.width() - 2 * pad)
        h = max(40, rect.height() - 2 * pad)
        xs = self._coords[:, 0]
        ys = self._coords[:, 1]
        x_min, x_max = float(np.min(xs)), float(np.max(xs))
        y_min, y_max = float(np.min(ys)), float(np.max(ys))
        dx = max(1e-6, x_max - x_min)
        dy = max(1e-6, y_max - y_min)

        color_map = {
            lbl: QtGui.QColor(_MOTIF_COLORS[i % len(_MOTIF_COLORS)])
            for i, lbl in enumerate(self._label_order)
        }

        # Subsample cleanly when recordings are huge so paint stays instant
        n = self._coords.shape[0]
        step = max(1, n // 1500)
        self._screen_pts = []
        for i in range(0, n, step):
            m = self._motifs[i]
            sx = pad + ((float(xs[i]) - x_min) / dx) * w
            sy = pad + (1.0 - (float(ys[i]) - y_min) / dy) * h
            col = QtGui.QColor(color_map.get(m, QtGui.QColor("#60a5fa")))
            if self._selected_motif and m != self._selected_motif:
                col.setAlpha(45)
                radius = 2.5
            else:
                col.setAlpha(210)
                radius = 4.0 if m == self._selected_motif else 3.2
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(col)
            painter.drawEllipse(QtCore.QPointF(sx, sy), radius, radius)
            self._screen_pts.append((sx, sy, m, int(self._frames[i])))

        # Compact legend
        painter.setFont(QtGui.QFont("Sans", 9))
        lx = pad
        ly = 14
        for lbl in self._label_order[:8]:
            c = color_map[lbl]
            painter.setBrush(c)
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawEllipse(QtCore.QPointF(lx, ly - 3), 4, 4)
            painter.setPen(QtGui.QColor("#e2e8f0"))
            painter.drawText(int(lx + 8), int(ly), lbl)
            lx += 78

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._screen_pts:
            return
        pos = event.position() if hasattr(event, "position") else event.localPos()
        px, py = float(pos.x()), float(pos.y())
        best_dist = 18.0
        best_hit: Optional[Tuple[str, int]] = None
        for sx, sy, m, fr in self._screen_pts:
            d = ((sx - px) ** 2 + (sy - py) ** 2) ** 0.5
            if d < best_dist:
                best_dist = d
                best_hit = (m, fr)
        if best_hit is not None:
            self._selected_motif = best_hit[0]
            self.update()
            self.motifClicked.emit(best_hit[0], best_hit[1])


class MotifMontageCanvas(QtWidgets.QWidget):
    """Pure-Qt 3x3 exemplar frame montage for inspecting discovered behavioral motifs."""

    exemplarClicked = QtCore.Signal(int)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(240, 150)
        self._motif_id: str = ""
        self._tiles: List[Tuple[int, str, Optional[QtGui.QImage]]] = []

    def set_exemplars(
        self,
        motif_id: str,
        exemplar_frames: Sequence[Tuple[int, str]],
        *,
        video_path: Optional[str | Path] = None,
    ) -> None:
        self._motif_id = str(motif_id or "")
        self._tiles = []
        vpath = Path(video_path).expanduser() if video_path else None
        cap = None
        if vpath is not None and vpath.is_file():
            try:
                import cv2

                cap = cv2.VideoCapture(str(vpath))
                if not cap.isOpened():
                    cap = None
            except Exception:
                cap = None
        try:
            for fr, caption in list(exemplar_frames)[:9]:
                qimg: Optional[QtGui.QImage] = None
                if cap is not None:
                    try:
                        import cv2

                        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(fr)))
                        ok, bgr = cap.read()
                        if ok and bgr is not None:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            h, w, _ = rgb.shape
                            qimg = QtGui.QImage(
                                rgb.data,
                                w,
                                h,
                                int(rgb.strides[0]),
                                QtGui.QImage.Format_RGB888,
                            ).copy()
                    except Exception:
                        qimg = None
                self._tiles.append((int(fr), str(caption), qimg))
        finally:
            if cap is not None:
                cap.release()
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        rect = self.rect()
        painter.fillRect(rect, QtGui.QColor("#0f172a"))
        painter.setPen(QtGui.QPen(QtGui.QColor("#334155"), 1))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))
        if not self._tiles:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(
                rect,
                QtCore.Qt.AlignCenter,
                "Select a motif to inspect its 3×3 exemplar clip montage.",
            )
            return
        cols, rows = 3, 3
        cw = max(20, rect.width() // cols)
        ch = max(20, rect.height() // rows)
        for idx, (fr, caption, qimg) in enumerate(self._tiles[:9]):
            r, c = divmod(idx, cols)
            cell = QtCore.QRect(c * cw + 2, r * ch + 2, cw - 4, ch - 4)
            painter.fillRect(cell, QtGui.QColor("#1e293b"))
            if qimg is not None and not qimg.isNull():
                scaled = qimg.scaled(
                    cell.size(),
                    QtCore.Qt.KeepAspectRatio,
                    QtCore.Qt.SmoothTransformation,
                )
                ox = cell.x() + (cell.width() - scaled.width()) // 2
                oy = cell.y() + (cell.height() - scaled.height()) // 2
                painter.drawImage(ox, oy, scaled)
            painter.setPen(QtGui.QColor("#f8fafc"))
            painter.drawText(
                cell.adjusted(4, 2, -4, -2),
                QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft,
                f"#{fr} {caption}",
            )

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._tiles:
            return
        pos = event.position() if hasattr(event, "position") else event.localPos()
        cw = max(1, self.width() // 3)
        ch = max(1, self.height() // 3)
        idx = int(pos.y() // ch) * 3 + int(pos.x() // cw)
        if 0 <= idx < len(self._tiles):
            self.exemplarClicked.emit(int(self._tiles[idx][0]))


class ActiveBehaviorMotifDialog(QtWidgets.QDialog):
    """GUI workbench for unsupervised motif discovery, NBO naming, and A-SOiD active learning."""

    jumpToFrameRequested = QtCore.Signal(int)
    replayBoutRequested = QtCore.Signal(int, int)

    def __init__(
        self,
        *,
        tracking_csv: Optional[str | Path] = None,
        events_csv: Optional[str | Path] = None,
        video_path: Optional[str | Path] = None,
        fps: float = 30.0,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Active Behavior Classifier & Unsupervised Motif Explorer")
        self.resize(1040, 740)

        self._video_path: Optional[Path] = (
            Path(video_path).expanduser().resolve() if video_path else None
        )
        self._table: Optional[SpatiotemporalFeatureTable] = None
        self._motif_report: Optional[MotifDiscoveryReport] = None
        self._clf_report: Optional[ActiveClassifierReport] = None
        self._uncertain_bouts: List[UncertainBoutCandidate] = []
        self._triage_overrides: Dict[int, str] = {}  # candidate index -> assigned label
        self._seed_indices: List[int] = []
        self._seed_labels: List[str] = []
        self._retrain_round: int = 0
        self._motif_names: Dict[str, str] = {}

        self._build_ui(
            tracking_csv=str(tracking_csv or ""),
            events_csv=str(events_csv or ""),
            fps=float(fps if fps > 0 else 30.0),
        )
        self._install_scoped_shortcuts()

    def _build_ui(self, *, tracking_csv: str, events_csv: str, fps: float) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Shared source bar
        src_grid = QtWidgets.QGridLayout()
        src_grid.addWidget(QtWidgets.QLabel("Tracking CSV:", self), 0, 0)
        self.tracking_edit = QtWidgets.QLineEdit(tracking_csv, self)
        src_grid.addWidget(self.tracking_edit, 0, 1)
        browse_trk = QtWidgets.QPushButton("Browse…", self)
        browse_trk.clicked.connect(self._browse_tracking_csv)
        src_grid.addWidget(browse_trk, 0, 2)

        src_grid.addWidget(QtWidgets.QLabel("FPS:", self), 0, 3)
        self.fps_spin = QtWidgets.QDoubleSpinBox(self)
        self.fps_spin.setRange(0.1, 1000.0)
        self.fps_spin.setDecimals(2)
        self.fps_spin.setValue(fps)
        src_grid.addWidget(self.fps_spin, 0, 4)

        src_grid.addWidget(QtWidgets.QLabel("Seed Events CSV:", self), 1, 0)
        self.events_edit = QtWidgets.QLineEdit(events_csv, self)
        self.events_edit.setPlaceholderText(
            "Optional for Active Learning tab (BORIS/Annolid events CSV)"
        )
        src_grid.addWidget(self.events_edit, 1, 1)
        browse_ev = QtWidgets.QPushButton("Browse…", self)
        browse_ev.clicked.connect(self._browse_events_csv)
        src_grid.addWidget(browse_ev, 1, 2)

        src_grid.addWidget(QtWidgets.QLabel("px/cm:", self), 1, 3)
        self.px_per_cm_spin = QtWidgets.QDoubleSpinBox(self)
        self.px_per_cm_spin.setRange(0.0, 5000.0)
        self.px_per_cm_spin.setDecimals(2)
        self.px_per_cm_spin.setSpecialValueText("Pixels")
        self.px_per_cm_spin.setValue(0.0)
        src_grid.addWidget(self.px_per_cm_spin, 1, 4)
        root.addLayout(src_grid)

        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(self._build_motif_tab(), "Unsupervised Motif Explorer & NBO")
        self.tabs.addTab(
            self._build_active_tab(), "A-SOiD Active Learning & Explainability"
        )
        root.addWidget(self.tabs, 1)

        footer = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel("Ready.", self)
        footer.addWidget(self.status_label, 1)
        close_btn = QtWidgets.QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def _build_motif_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(tab)

        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Motifs (K):", tab))
        self.n_motifs_spin = QtWidgets.QSpinBox(tab)
        self.n_motifs_spin.setRange(2, 20)
        self.n_motifs_spin.setValue(6)
        bar.addWidget(self.n_motifs_spin)

        self.discover_btn = QtWidgets.QPushButton("Discover Motifs", tab)
        self.discover_btn.clicked.connect(self.run_motif_discovery)
        bar.addWidget(self.discover_btn)

        self.load_emb_btn = QtWidgets.QPushButton("Import Embeddings (.npz)…", tab)
        self.load_emb_btn.setToolTip(
            "Cluster cached EmbeddingGemma 2 or custom (T, D) frame/clip embeddings (.npz)"
        )
        self.load_emb_btn.clicked.connect(self._browse_embeddings_npz)
        bar.addWidget(self.load_emb_btn)

        bar.addSpacing(12)
        bar.addWidget(QtWidgets.QLabel("Rename / NBO lookup:", tab))
        self.nbo_query_edit = QtWidgets.QLineEdit(tab)
        self.nbo_query_edit.setPlaceholderText("e.g. grooming, freezing, rearing…")
        self.nbo_query_edit.textChanged.connect(self._update_nbo_suggestions)
        bar.addWidget(self.nbo_query_edit, 1)

        self.nbo_combo = QtWidgets.QComboBox(tab)
        self.nbo_combo.setMinimumWidth(210)
        bar.addWidget(self.nbo_combo)

        self.apply_motif_name_btn = QtWidgets.QPushButton(
            "Assign Name to Selected", tab
        )
        self.apply_motif_name_btn.clicked.connect(self._assign_name_to_selected_motif)
        bar.addWidget(self.apply_motif_name_btn)

        self.promote_motifs_btn = QtWidgets.QPushButton("Promote to Events CSV…", tab)
        self.promote_motifs_btn.clicked.connect(self._promote_motifs_dialog)
        bar.addWidget(self.promote_motifs_btn)
        lay.addLayout(bar)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, tab)
        self.scatter_canvas = MotifScatterCanvas(splitter)
        self.scatter_canvas.motifClicked.connect(self._on_scatter_motif_clicked)
        splitter.addWidget(self.scatter_canvas)

        right = QtWidgets.QWidget(splitter)
        rlay = QtWidgets.QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 0, 0)
        self.motif_table = QtWidgets.QTableWidget(0, 5, right)
        self.motif_table.setHorizontalHeaderLabels(
            [
                "Motif ID",
                "Assigned Name",
                "Usage %",
                "Exemplar Start Frame",
                "Exemplar Duration (s)",
            ]
        )
        self.motif_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.motif_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.motif_table.horizontalHeader().setStretchLastSection(True)
        self.motif_table.itemSelectionChanged.connect(self._on_motif_row_selected)
        self.motif_table.cellDoubleClicked.connect(self._on_motif_row_double_clicked)
        rlay.addWidget(self.motif_table, 1)

        self.motif_metrics_label = QtWidgets.QLabel("", right)
        self.motif_metrics_label.setWordWrap(True)
        rlay.addWidget(self.motif_metrics_label)

        self.montage_canvas = MotifMontageCanvas(right)
        self.montage_canvas.exemplarClicked.connect(self.jumpToFrameRequested.emit)
        rlay.addWidget(self.montage_canvas, 1)
        splitter.addWidget(right)
        splitter.setSizes([460, 520])
        lay.addWidget(splitter, 1)

        self._update_nbo_suggestions("")
        return tab

    def _build_active_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(tab)

        bar = QtWidgets.QHBoxLayout()
        self.train_clf_btn = QtWidgets.QPushButton(
            "Train Explainable Classifier & Query Bouts", tab
        )
        self.train_clf_btn.clicked.connect(self.run_active_training)
        bar.addWidget(self.train_clf_btn)

        self.retrain_btn = QtWidgets.QPushButton("Retrain with Relabels (R)", tab)
        self.retrain_btn.setToolTip(
            "Merge human-relabeled uncertain bouts into the training set, retrain immediately, and re-query uncertain bouts"
        )
        self.retrain_btn.clicked.connect(self.retrain_with_relabels)
        bar.addWidget(self.retrain_btn)

        self.export_triage_btn = QtWidgets.QPushButton(
            "Export Relabeled Bouts CSV…", tab
        )
        self.export_triage_btn.clicked.connect(self._export_triage_csv_dialog)
        bar.addWidget(self.export_triage_btn)

        self.cv_summary_label = QtWidgets.QLabel("Not trained yet.", tab)
        bar.addWidget(self.cv_summary_label, 1)
        lay.addLayout(bar)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, tab)

        left = QtWidgets.QWidget(splitter)
        llay = QtWidgets.QVBoxLayout(left)
        llay.setContentsMargins(0, 0, 0, 0)
        llay.addWidget(
            QtWidgets.QLabel(
                "Uncertain Bout Triage Queue (Double-click to Jump):", left
            )
        )
        self.triage_table = QtWidgets.QTableWidget(0, 6, left)
        self.triage_table.setHorizontalHeaderLabels(
            ["Frames", "Time (s)", "Entropy", "Top Pred", "Runner-Up", "Human Label"]
        )
        self.triage_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.triage_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.triage_table.horizontalHeader().setStretchLastSection(True)
        self.triage_table.itemSelectionChanged.connect(self._on_triage_row_selected)
        self.triage_table.cellDoubleClicked.connect(self._on_triage_row_double_clicked)
        llay.addWidget(self.triage_table, 1)

        relabel_row = QtWidgets.QHBoxLayout()
        self.relabel_combo = QtWidgets.QComboBox(left)
        relabel_row.addWidget(self.relabel_combo, 1)
        self.confirm_relabel_btn = QtWidgets.QPushButton("Apply Label (Enter)", left)
        self.confirm_relabel_btn.clicked.connect(self._apply_selected_triage_label)
        relabel_row.addWidget(self.confirm_relabel_btn)
        self.jump_triage_btn = QtWidgets.QPushButton("Jump to Frame", left)
        self.jump_triage_btn.clicked.connect(self._jump_selected_triage_frame)
        relabel_row.addWidget(self.jump_triage_btn)
        self.replay_triage_btn = QtWidgets.QPushButton("Replay Clip (Space)", left)
        self.replay_triage_btn.clicked.connect(self._replay_selected_triage_bout)
        relabel_row.addWidget(self.replay_triage_btn)
        llay.addLayout(relabel_row)
        splitter.addWidget(left)

        right = QtWidgets.QWidget(splitter)
        rlay = QtWidgets.QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.addWidget(
            QtWidgets.QLabel(
                "Feature Importance & Local Attribution (Why This Call?):", right
            )
        )
        self.explain_text = QtWidgets.QPlainTextEdit(right)
        self.explain_text.setReadOnly(True)
        rlay.addWidget(self.explain_text, 1)
        splitter.addWidget(right)
        splitter.setSizes([600, 380])
        lay.addWidget(splitter, 1)
        return tab

    def _install_scoped_shortcuts(self) -> None:
        # Scoped strictly to dialog so main-window Ctrl+Z / Ctrl+S / Delete are never hijacked
        for digit in range(1, 10):
            sc = QtWidgets.QShortcut(QtGui.QKeySequence(str(digit)), self)
            sc.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(
                lambda idx=digit - 1: self._quick_assign_class_index(idx)
            )
        retrain_sc = QtWidgets.QShortcut(QtGui.QKeySequence("R"), self)
        retrain_sc.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        retrain_sc.activated.connect(self._on_retrain_shortcut)
        replay_sc = QtWidgets.QShortcut(QtGui.QKeySequence("Space"), self)
        replay_sc.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        replay_sc.activated.connect(self._on_replay_shortcut)

    def _browse_tracking_csv(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Tracking CSV", "", "CSV Files (*.csv)"
        )
        if path:
            self.tracking_edit.setText(path)

    def _browse_events_csv(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Seed Behavior Events CSV", "", "CSV/TSV Files (*.csv *.tsv)"
        )
        if path:
            self.events_edit.setText(path)

    def _ensure_feature_table(self) -> SpatiotemporalFeatureTable:
        trk = self.tracking_edit.text().strip()
        if not trk:
            raise ValueError("Specify a tracking CSV path first.")
        ppc = float(self.px_per_cm_spin.value())
        self._table = extract_spatiotemporal_features(
            trk,
            fps=float(self.fps_spin.value()),
            px_per_cm=ppc if ppc > 0.0 else None,
        )
        return self._table

    def _update_nbo_suggestions(self, text: str) -> None:
        self.nbo_combo.clear()
        for term in suggest_nbo_terms(text, limit=8):
            self.nbo_combo.addItem(f"{term.label} ({term.nbo_id})", term.label)

    def run_motif_discovery(self) -> Optional[MotifDiscoveryReport]:
        try:
            table = self._ensure_feature_table()
            report = discover_behavioral_motifs(
                table,
                n_motifs=int(self.n_motifs_spin.value()),
                seed=42,
            )
        except Exception as exc:
            self.status_label.setText(f"Motif discovery failed: {exc}")
            return None

        self._motif_report = report
        self._motif_names = {m: m for m in report.motif_labels}
        self.scatter_canvas.set_embedding(
            report.embedding_2d,
            report.frame_motifs,
            table.frames,
            report.motif_labels,
        )
        self._populate_motif_table()
        evr = report.pca_explained_variance_ratio
        pc12 = (evr[0] + (evr[1] if len(evr) > 1 else 0.0)) * 100.0 if evr else 0.0
        self.motif_metrics_label.setText(
            f"Subject: {report.subject} | Bouts: {len(report.bouts)} | "
            f"Transition Entropy: {report.transition_entropy_bits:.3f} bits | "
            f"PCA PC1+PC2 Variance: {pc12:.1f}%"
        )
        self.status_label.setText(
            f"Discovered {report.n_motifs} behavioral motifs ({len(report.bouts)} bouts)."
        )
        return report

    def _populate_motif_table(self) -> None:
        self.motif_table.setRowCount(0)
        if self._motif_report is None:
            return
        labels = list(self._motif_report.motif_labels)
        self.motif_table.setRowCount(len(labels))
        for r_idx, m_id in enumerate(labels):
            usage_pct = 100.0 * float(self._motif_report.usage_fraction.get(m_id, 0.0))
            ex_list = self._motif_report.exemplars_by_motif.get(m_id) or []
            ex_frame = str(ex_list[0].start_frame) if ex_list else "—"
            ex_dur = f"{ex_list[0].duration_s:.2f}" if ex_list else "—"
            vals = [
                m_id,
                self._motif_names.get(m_id, m_id),
                f"{usage_pct:.1f}%",
                ex_frame,
                ex_dur,
            ]
            for c_idx, txt in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(txt)
                if c_idx == 0 and ex_list:
                    item.setData(QtCore.Qt.UserRole, int(ex_list[0].start_frame))
                self.motif_table.setItem(r_idx, c_idx, item)

    def _on_scatter_motif_clicked(self, motif_id: str, frame_idx: int) -> None:
        for r in range(self.motif_table.rowCount()):
            it = self.motif_table.item(r, 0)
            if it is not None and it.text() == motif_id:
                self.motif_table.selectRow(r)
                break
        self.jumpToFrameRequested.emit(int(frame_idx))

    def _on_motif_row_selected(self) -> None:
        row = self.motif_table.currentRow()
        if row < 0:
            return
        it = self.motif_table.item(row, 0)
        if it is not None:
            m_id = it.text()
            self.scatter_canvas.set_selected_motif(m_id)
            if self._motif_report is not None:
                ex_list = self._motif_report.exemplars_by_motif.get(m_id) or []
                frames_info = [
                    (
                        (b.start_frame + b.end_frame) // 2,
                        f"{b.duration_s:.1f}s",
                    )
                    for b in ex_list[:9]
                ]
                self.montage_canvas.set_exemplars(
                    m_id, frames_info, video_path=self._video_path
                )

    def _browse_embeddings_npz(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Embeddings NPZ", "", "NumPy Archive (*.npz)"
        )
        if path:
            self.load_embeddings_npz(path)

    def load_embeddings_npz(
        self, npz_path: str | Path
    ) -> Optional[MotifDiscoveryReport]:
        """Discover motifs directly from a cached EmbeddingGemma 2 / custom ``.npz`` archive."""
        try:
            data = np.load(str(Path(npz_path).expanduser().resolve()))
            emb = None
            for key in ("embeddings", "frame_embeddings", "features", "X"):
                if key in data:
                    emb = np.asarray(data[key], dtype=np.float64)
                    break
            if emb is None and data.files:
                emb = np.asarray(data[data.files[0]], dtype=np.float64)
            if emb is None or emb.ndim != 2:
                raise ValueError(
                    "NPZ file does not contain a 2-D (T, D) embeddings array."
                )
            frames = (
                np.asarray(data["frames"], dtype=np.int64)
                if "frames" in data and len(data["frames"]) == emb.shape[0]
                else np.arange(emb.shape[0], dtype=np.int64)
            )
            report = discover_motifs_from_embeddings(
                emb,
                frames=frames,
                fps=float(self.fps_spin.value()),
                n_motifs=int(self.n_motifs_spin.value()),
                seed=42,
            )
        except Exception as exc:
            self.status_label.setText(f"Embedding motif discovery failed: {exc}")
            return None

        self._motif_report = report
        self._motif_names = {m: m for m in report.motif_labels}
        self.scatter_canvas.set_embedding(
            report.embedding_2d, report.frame_motifs, frames, report.motif_labels
        )
        self._populate_motif_table()
        self.status_label.setText(
            f"Discovered {report.n_motifs} motifs from {emb.shape[0]}×{emb.shape[1]} embeddings."
        )
        return report

    def _on_motif_row_double_clicked(self, row: int, _col: int) -> None:
        it = self.motif_table.item(row, 0)
        if it is not None:
            fr = it.data(QtCore.Qt.UserRole)
            if fr is not None:
                self.jumpToFrameRequested.emit(int(fr))

    def _assign_name_to_selected_motif(self) -> None:
        row = self.motif_table.currentRow()
        if row < 0 or self._motif_report is None:
            return
        it = self.motif_table.item(row, 0)
        if it is None:
            return
        m_id = it.text()
        custom = self.nbo_query_edit.text().strip()
        nbo_pick = str(self.nbo_combo.currentData() or "").strip()
        new_name = custom or nbo_pick or m_id
        self._motif_names[m_id] = new_name
        self._populate_motif_table()
        self.motif_table.selectRow(row)
        self.status_label.setText(f"Assigned '{new_name}' to {m_id}.")

    def _promote_motifs_dialog(self) -> None:
        if self._motif_report is None:
            self.status_label.setText("Run motif discovery before promoting.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Promote Motifs to Events CSV",
            "motif_events.csv",
            "CSV Files (*.csv)",
        )
        if not path:
            return
        out = promote_motifs_to_events_csv(
            self._motif_report, path, name_map=self._motif_names
        )
        self.status_label.setText(f"Promoted motif ethogram to {out.name}.")

    def run_active_training(self) -> Optional[ActiveClassifierReport]:
        try:
            table = self._ensure_feature_table()
            ev_path = self.events_edit.text().strip()
            if not ev_path:
                raise ValueError(
                    "Provide a seed Behavior Events CSV to train the classifier."
                )
            parsed = read_parsed_event_rows(Path(ev_path).expanduser().resolve())
            intervals, _w = extract_behavior_intervals(parsed)
            if not intervals:
                raise ValueError(
                    "No valid behavior intervals found in seed events CSV."
                )

            # Align frame timestamps to seed behavior intervals
            y_idx: List[int] = []
            y_labels: List[str] = []
            for i, t_s in enumerate(table.timestamps_s.tolist()):
                for iv in intervals:
                    if iv.start <= float(t_s) <= iv.end:
                        y_idx.append(i)
                        y_labels.append(iv.behavior)
                        break
            if len(set(y_labels)) < 2:
                raise ValueError(
                    "Seed events must overlap at least 2 distinct behavior classes on the tracking timeline."
                )

            report = train_active_behavior_classifier(
                table.matrix[y_idx],
                y_labels,
                feature_names=table.feature_names,
            )
            bouts = query_uncertain_bouts(
                report.classifier,
                table,
                top_k=20,
                exclude_frames=[int(table.frames[i]) for i in y_idx],
            )
        except Exception as exc:
            self.status_label.setText(f"Active-learning training failed: {exc}")
            return None

        self._clf_report = report
        self._seed_indices = list(y_idx)
        self._seed_labels = list(y_labels)
        self._retrain_round = 1
        self._uncertain_bouts = bouts
        self._triage_overrides = {}

        self.relabel_combo.clear()
        for cls in report.classes:
            self.relabel_combo.addItem(cls)

        self.cv_summary_label.setText(
            f"CV ({report.split_mode}, {report.cv_folds} folds): "
            f"Acc={report.cv_accuracy * 100.0:.1f}%, Macro-F1={report.cv_macro_f1:.3f}"
        )
        self._populate_triage_table()
        self._render_global_importances()
        self.status_label.setText(
            f"Trained classifier on {len(y_idx)} frames; queued {len(bouts)} uncertain bout(s)."
        )
        return report

    def _populate_triage_table(self) -> None:
        self.triage_table.setRowCount(len(self._uncertain_bouts))
        for i, cand in enumerate(self._uncertain_bouts):
            assigned = self._triage_overrides.get(i, "")
            vals = [
                f"{cand.start_frame}–{cand.end_frame}",
                f"{cand.start_time_s:.2f}–{cand.end_time_s:.2f}",
                f"{cand.mean_entropy:.3f}",
                cand.top_class,
                cand.runner_up_class,
                assigned,
            ]
            for c_idx, txt in enumerate(vals):
                self.triage_table.setItem(i, c_idx, QtWidgets.QTableWidgetItem(txt))

    def _render_global_importances(self) -> None:
        if self._clf_report is None:
            return
        lines = [
            f"Split mode: {self._clf_report.split_mode}",
            f"CV Accuracy: {self._clf_report.cv_accuracy * 100.0:.1f}% | Macro-F1: {self._clf_report.cv_macro_f1:.3f}",
            "",
            "Top Feature Importances by Behavior:",
        ]
        for cls, fmap in self._clf_report.feature_importances.items():
            top_items = list(fmap.items())[:5]
            top_str = ", ".join(f"{k}={v:.2f}" for k, v in top_items)
            lines.append(f"  - {cls}: {top_str}")
        self.explain_text.setPlainText("\n".join(lines))

    def _on_triage_row_selected(self) -> None:
        row = self.triage_table.currentRow()
        if (
            row < 0
            or row >= len(self._uncertain_bouts)
            or self._clf_report is None
            or self._table is None
        ):
            return
        cand = self._uncertain_bouts[row]
        mid_frame = (cand.start_frame + cand.end_frame) // 2
        idx = int(np.argmin(np.abs(self._table.frames - mid_frame)))
        exp = self._clf_report.classifier.explain_frame(
            self._table.matrix[idx], top_k=6
        )
        lines = [
            f"Selected Uncertain Bout: frames {cand.start_frame}–{cand.end_frame} "
            f"({cand.start_time_s:.2f}–{cand.end_time_s:.2f} s)",
            f"Predicted: {exp['predicted_class']} | Runner-up: {cand.runner_up_class}",
            f"Entropy: {cand.mean_entropy:.3f} | Min Margin: {cand.min_margin:.3f}",
            "",
            "Local Frame Feature Attributions (Additive Log-Odds):",
        ]
        for item in exp["top_feature_contributions"]:
            sign = "+" if item["contribution"] >= 0 else ""
            lines.append(f"  {item['feature']}: {sign}{item['contribution']:.4f}")
        self.explain_text.setPlainText("\n".join(lines))

    def _on_triage_row_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._uncertain_bouts):
            self.jumpToFrameRequested.emit(int(self._uncertain_bouts[row].start_frame))

    def _jump_selected_triage_frame(self) -> None:
        row = self.triage_table.currentRow()
        if 0 <= row < len(self._uncertain_bouts):
            self.jumpToFrameRequested.emit(int(self._uncertain_bouts[row].start_frame))

    def _on_replay_shortcut(self) -> None:
        if self.tabs.currentIndex() == 1:
            self._replay_selected_triage_bout()
        elif self.tabs.currentIndex() == 0:
            self._replay_selected_motif_exemplar()

    def _replay_selected_motif_exemplar(self) -> None:
        if self._motif_report is None:
            return
        row = self.motif_table.currentRow()
        if row < 0:
            return
        it = self.motif_table.item(row, 0)
        if it is None:
            return
        ex_list = self._motif_report.exemplars_by_motif.get(it.text()) or []
        if ex_list:
            ex = ex_list[0]
            self.replayBoutRequested.emit(int(ex.start_frame), int(ex.end_frame))
            self.jumpToFrameRequested.emit(int(ex.start_frame))

    def _replay_selected_triage_bout(self) -> None:
        row = self.triage_table.currentRow()
        if 0 <= row < len(self._uncertain_bouts):
            cand = self._uncertain_bouts[row]
            self.replayBoutRequested.emit(int(cand.start_frame), int(cand.end_frame))
            self.jumpToFrameRequested.emit(int(cand.start_frame))

    def _apply_selected_triage_label(self) -> None:
        row = self.triage_table.currentRow()
        if row < 0 or row >= len(self._uncertain_bouts):
            return
        label = self.relabel_combo.currentText().strip()
        if not label:
            return
        self._triage_overrides[row] = label
        self._populate_triage_table()
        if row + 1 < len(self._uncertain_bouts):
            self.triage_table.selectRow(row + 1)

    def _quick_assign_class_index(self, cls_idx: int) -> None:
        if self.tabs.currentIndex() != 1:
            return
        if 0 <= cls_idx < self.relabel_combo.count():
            self.relabel_combo.setCurrentIndex(cls_idx)
            self._apply_selected_triage_label()

    def _on_retrain_shortcut(self) -> None:
        if self.tabs.currentIndex() == 1:
            self.retrain_with_relabels()

    def retrain_with_relabels(self) -> Optional[ActiveClassifierReport]:
        """Merge human triage overrides into training labels, retrain in-place, and refresh queue."""
        if self._table is None or not self._seed_indices:
            self.status_label.setText(
                "Run initial training before retraining with relabels."
            )
            return None
        if not self._triage_overrides:
            self.status_label.setText(
                "Label at least one uncertain bout first, then press R to retrain."
            )
            return None

        label_by_row: Dict[int, str] = {
            idx: lbl for idx, lbl in zip(self._seed_indices, self._seed_labels)
        }
        added_frames = 0
        for cand_idx, new_label in self._triage_overrides.items():
            if not (0 <= cand_idx < len(self._uncertain_bouts)):
                continue
            cand = self._uncertain_bouts[cand_idx]
            mask = (self._table.frames >= cand.start_frame) & (
                self._table.frames <= cand.end_frame
            )
            for row_i in np.flatnonzero(mask).tolist():
                label_by_row[int(row_i)] = new_label
                added_frames += 1

        ordered_idx = sorted(label_by_row.keys())
        ordered_y = [label_by_row[i] for i in ordered_idx]
        if len(set(ordered_y)) < 2:
            self.status_label.setText(
                "Retraining requires at least 2 distinct behavior classes across labeled frames."
            )
            return None
        report = train_active_behavior_classifier(
            self._table.matrix[ordered_idx],
            ordered_y,
            feature_names=self._table.feature_names,
        )
        bouts = query_uncertain_bouts(
            report.classifier,
            self._table,
            top_k=20,
            exclude_frames=[int(self._table.frames[i]) for i in ordered_idx],
        )
        self._clf_report = report
        self._seed_indices = ordered_idx
        self._seed_labels = ordered_y
        self._retrain_round += 1
        self._uncertain_bouts = bouts
        self._triage_overrides = {}

        self.cv_summary_label.setText(
            f"Round {self._retrain_round} CV ({report.split_mode}, {report.cv_folds} folds): "
            f"Acc={report.cv_accuracy * 100.0:.1f}%, Macro-F1={report.cv_macro_f1:.3f} "
            f"(+{added_frames} active frames)"
        )
        self._populate_triage_table()
        self._render_global_importances()
        self.status_label.setText(
            f"Active-learning round {self._retrain_round} complete ({len(ordered_idx)} total labeled frames)."
        )
        return report

    def _export_triage_csv_dialog(self) -> None:
        if not self._triage_overrides or self._table is None:
            self.status_label.setText(
                "Label at least one uncertain bout before exporting."
            )
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Active-Learning Relabeled Bouts",
            "active_relabels.csv",
            "CSV Files (*.csv)",
        )
        if not path:
            return
        lines = ["time,subject,behavior,status,comment"]
        for idx, label in sorted(self._triage_overrides.items()):
            cand = self._uncertain_bouts[idx]
            lines.append(
                f"{cand.start_time_s:.4f},{self._table.subject},{label},START,active_triage"
            )
            lines.append(
                f"{cand.end_time_s:.4f},{self._table.subject},{label},STOP,active_triage"
            )
        dst = Path(path).expanduser().resolve()
        atomic_write_text(dst, "\n".join(lines) + "\n")
        self.status_label.setText(
            f"Exported {len(self._triage_overrides)} relabeled bout(s) to {dst.name}."
        )

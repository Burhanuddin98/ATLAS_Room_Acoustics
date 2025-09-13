from __future__ import annotations
from PySide6 import QtCore, QtWidgets
from atlas.core.materials import MaterialLibrary, Material
from atlas.io.materials import search_materials

class MaterialsPanel(QtWidgets.QWidget):
    assignRequested = QtCore.Signal(str)  # emits material name

    def __init__(self, lib: MaterialLibrary, parent=None):
        super().__init__(parent)
        self.lib = lib
        self._build_ui()
        self._refresh('')

    def _build_ui(self):
        v = QtWidgets.QVBoxLayout(self); v.setContentsMargins(6,6,6,6); v.setSpacing(6)

        searchRow = QtWidgets.QHBoxLayout()
        self.searchEdit = QtWidgets.QLineEdit(); self.searchEdit.setPlaceholderText('Search materials…')
        self.searchEdit.textChanged.connect(self._refresh)
        searchRow.addWidget(self.searchEdit)

        self.list = QtWidgets.QListWidget()
        self.list.itemSelectionChanged.connect(self._update_details)
        self.list.itemDoubleClicked.connect(self._emit_assign)

        self.details = QtWidgets.QTextEdit(); self.details.setReadOnly(True); self.details.setFixedHeight(120)

        btnRow = QtWidgets.QHBoxLayout()
        self.btnAssign = QtWidgets.QPushButton('Assign to Selected Mesh')
        self.btnAssign.clicked.connect(self._emit_assign)
        btnRow.addWidget(self.btnAssign)

        v.addLayout(searchRow); v.addWidget(self.list); v.addWidget(self.details); v.addLayout(btnRow)

    def _refresh(self, text: str):
        names = search_materials(self.lib, text)
        self.list.clear()
        for n in names:
            self.list.addItem(n)
        if self.list.count():
            self.list.setCurrentRow(0)

    def _update_details(self):
        items = self.list.selectedItems()
        if not items: 
            self.details.setPlainText('')
            return
        name = items[0].text()
        m = self.lib.get(name)
        if not m:
            self.details.setPlainText('')
            return
        lines = [f'Name: {m.name}', f'Kind: {m.kind}', f'Bands: {len(m.bands_hz)} ({m.bands_hz[0]}–{m.bands_hz[-1]} Hz)']
        if m.notes: lines.append(f'Notes: {m.notes}')
        # quick NRC-ish summary around 250–2k if present
        try:
            idxs = [m.bands_hz.index(x) for x in (250,500,1000,2000) if x in m.bands_hz]
            if idxs:
                nrc = sum(m.alpha[i] for i in idxs)/len(idxs)
                lines.append(f'~Midband α (≈NRC): {nrc:.2f}')
        except Exception:
            pass
        self.details.setPlainText('\n'.join(lines))

    def _emit_assign(self):
        items = self.list.selectedItems()
        if not items: 
            return
        self.assignRequested.emit(items[0].text())

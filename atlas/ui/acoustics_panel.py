# -*- coding: utf-8 -*-
from __future__ import annotations
from PySide6 import QtCore, QtWidgets

class AcousticsPanel(QtWidgets.QWidget):
    runRequested = QtCore.Signal(dict)         # emits config dict
    exportRequested = QtCore.Signal()          # (optional) future use

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("AcousticsPanel")

        # Controls
        self.srcX = QtWidgets.QDoubleSpinBox(); self.srcY = QtWidgets.QDoubleSpinBox(); self.srcZ = QtWidgets.QDoubleSpinBox()
        self.recX = QtWidgets.QDoubleSpinBox(); self.recY = QtWidgets.QDoubleSpinBox(); self.recZ = QtWidgets.QDoubleSpinBox()
        for sp in (self.srcX, self.srcY, self.srcZ, self.recX, self.recY, self.recZ):
            sp.setRange(-1e6, 1e6); sp.setDecimals(4); sp.setSingleStep(0.1)

        self.fs    = QtWidgets.QSpinBox(); self.fs.setRange(8000, 384000); self.fs.setValue(48000)
        self.tmax  = QtWidgets.QDoubleSpinBox(); self.tmax.setRange(0.1, 10.0); self.tmax.setDecimals(2); self.tmax.setValue(2.0)
        self.rays  = QtWidgets.QSpinBox(); self.rays.setRange(1000, 2000000); self.rays.setSingleStep(1000); self.rays.setValue(80000)
        self.bnc   = QtWidgets.QSpinBox(); self.bnc.setRange(0, 64); self.bnc.setValue(8)

        self.autoSR = QtWidgets.QCheckBox("Auto source/receiver (room-center heuristic)")
        self.autoSR.setChecked(True)

        self.runBtn = QtWidgets.QPushButton("Run IR")
        self.saveWav = QtWidgets.QCheckBox("Write WAV")
        self.saveCsv = QtWidgets.QCheckBox("Write CSV")
        self.saveWav.setChecked(True); self.saveCsv.setChecked(True)

        # Layout
        g = QtWidgets.QGridLayout(self); r=0
        g.addWidget(QtWidgets.QLabel("Source (m):"), r,0); g.addWidget(self.srcX, r,1); g.addWidget(self.srcY, r,2); g.addWidget(self.srcZ, r,3); r+=1
        g.addWidget(QtWidgets.QLabel("Receiver (m):"), r,0); g.addWidget(self.recX, r,1); g.addWidget(self.recY, r,2); g.addWidget(self.recZ, r,3); r+=1
        g.addWidget(self.autoSR, r,0,1,4); r+=1
        g.addWidget(QtWidgets.QLabel("Sample rate (Hz):"), r,0); g.addWidget(self.fs, r,1)
        g.addWidget(QtWidgets.QLabel("T_max (s):"), r,2); g.addWidget(self.tmax, r,3); r+=1
        g.addWidget(QtWidgets.QLabel("Rays:"), r,0); g.addWidget(self.rays, r,1)
        g.addWidget(QtWidgets.QLabel("Bounces:"), r,2); g.addWidget(self.bnc, r,3); r+=1
        g.addWidget(self.saveWav, r,0); g.addWidget(self.saveCsv, r,1); r+=1
        g.addWidget(self.runBtn, r,0,1,4)

        self.runBtn.clicked.connect(self._emitRun)

    def _emitRun(self):
        cfg = dict(
            fs=int(self.fs.value()),
            tmax=float(self.tmax.value()),
            rays=int(self.rays.value()),
            bounces=int(self.bnc.value()),
            auto=bool(self.autoSR.isChecked()),
            src=(float(self.srcX.value()), float(self.srcY.value()), float(self.srcZ.value())),
            rec=(float(self.recX.value()), float(self.recY.value()), float(self.recZ.value())),
            save_wav=bool(self.saveWav.isChecked()),
            save_csv=bool(self.saveCsv.isChecked()),
        )
        self.runRequested.emit(cfg)

    def setSR(self, src, rec):
        self.srcX.setValue(float(src[0])); self.srcY.setValue(float(src[1])); self.srcZ.setValue(float(src[2]))
        self.recX.setValue(float(rec[0])); self.recY.setValue(float(rec[1])); self.recZ.setValue(float(rec[2]))

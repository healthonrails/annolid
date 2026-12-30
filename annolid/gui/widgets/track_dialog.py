from __future__ import annotations

from pathlib import Path

from qtpy import QtCore
from qtpy import QtWidgets


class TrackDialog(QtWidgets.QDialog):
    """Dialog for selecting tracking model type, weights, config, and output folder."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setWindowTitle("Track animals and objects")

        self.score_threshold: float = 0.15
        self.algo: str = "Detectron2"
        self.config_file: str | None = None
        self.out_dir: str | None = None
        self.video_folder: str | None = None
        self.top_k: int = 100
        self.trained_model: str | None = None

        self._create_model_radio_buttons()
        self.slider = self._create_score_slider()
        self.top_k_slider = self._create_top_k_slider()

        qbtn = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        self.buttonbox = QtWidgets.QDialogButtonBox(qbtn)
        self.buttonbox.accepted.connect(self.accept)
        self.buttonbox.rejected.connect(self.reject)

        self.groupBoxModelFiles = QtWidgets.QGroupBox(
            "Please select a trained .pth model file"
        )
        self.inputModelFileLineEdit = QtWidgets.QLineEdit(self)
        self.inputModelFileButton = QtWidgets.QPushButton("Open", self)
        self.inputModelFileButton.clicked.connect(self.onInputModelFileButtonClicked)
        model_hbox_layout = QtWidgets.QHBoxLayout()
        model_hbox_layout.addWidget(self.inputModelFileLineEdit)
        model_hbox_layout.addWidget(self.inputModelFileButton)
        self.groupBoxModelFiles.setLayout(model_hbox_layout)

        self.groupBoxVideoFiles = QtWidgets.QGroupBox(
            "Please choose a folder with videos"
        )
        self.inputVideoFileLineEdit = QtWidgets.QLineEdit(self)
        self.inputVideoFileButton = QtWidgets.QPushButton("Open", self)
        self.inputVideoFileButton.clicked.connect(self.onInputVideoFolderButtonClicked)
        video_hbox_layout = QtWidgets.QHBoxLayout()
        video_hbox_layout.addWidget(self.inputVideoFileLineEdit)
        video_hbox_layout.addWidget(self.inputVideoFileButton)
        self.groupBoxVideoFiles.setLayout(video_hbox_layout)

        self.label1 = QtWidgets.QLabel("Please select class score threshold")
        self.inputFileLineEdit = QtWidgets.QLineEdit(self)
        self.inputFileButton = QtWidgets.QPushButton("Open", self)
        self.inputFileButton.clicked.connect(self.onInputFileButtonClicked)

        hbox_layout = QtWidgets.QHBoxLayout()
        self.groupBoxFiles = QtWidgets.QGroupBox("Please choose a config file")
        hbox_layout.addWidget(self.inputFileLineEdit)
        hbox_layout.addWidget(self.inputFileButton)
        self.groupBoxFiles.setLayout(hbox_layout)

        self.groupBoxOutDir = QtWidgets.QGroupBox(
            "Please choose output directory (Optional)"
        )
        self.outFileDirEdit = QtWidgets.QLineEdit(self)
        self.outDirButton = QtWidgets.QPushButton("Select", self)
        self.outDirButton.clicked.connect(self.onOutDirButtonClicked)
        hbox_layout_dir = QtWidgets.QHBoxLayout()
        hbox_layout_dir.addWidget(self.outFileDirEdit)
        hbox_layout_dir.addWidget(self.outDirButton)
        self.groupBoxOutDir.setLayout(hbox_layout_dir)

        self.label2 = QtWidgets.QLabel("Please select top k segmentations")
        self.top_k_slider.hide()
        self.label2.hide()

        vbox = QtWidgets.QVBoxLayout()
        vbox.addWidget(self.groupBox)
        vbox.addWidget(self.groupBoxVideoFiles)
        vbox.addWidget(self.groupBoxModelFiles)
        vbox.addWidget(self.label1)
        vbox.addWidget(self.slider)
        vbox.addWidget(self.groupBoxFiles)
        vbox.addWidget(self.label2)
        vbox.addWidget(self.top_k_slider)
        vbox.addWidget(self.groupBoxOutDir)
        vbox.addWidget(self.buttonbox)

        self.setLayout(vbox)
        self.show()

    def _create_model_radio_buttons(self) -> None:
        self.groupBox = QtWidgets.QGroupBox("Please choose a model type")
        hbox_layout = QtWidgets.QHBoxLayout()
        self.radio_btn1 = QtWidgets.QRadioButton("Detectron2")
        self.radio_btn1.setChecked(True)
        self.radio_btn1.toggled.connect(self.onRadioButtonChecked)
        hbox_layout.addWidget(self.radio_btn1)
        self.radio_btn3 = QtWidgets.QRadioButton("Predictions")
        self.radio_btn3.toggled.connect(self.onRadioButtonChecked)
        self.radio_btn3.setEnabled(True)
        hbox_layout.addWidget(self.radio_btn3)
        self.groupBox.setLayout(hbox_layout)

    # Backward-compatible alias for legacy callers.
    raidoButtons = _create_model_radio_buttons

    def _create_score_slider(self) -> QtWidgets.QSlider:
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(100)
        slider.setValue(15)
        slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        slider.setTickInterval(1)
        slider.valueChanged.connect(self.onSliderChange)
        return slider

    def _create_top_k_slider(self) -> QtWidgets.QSlider:
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(200)
        slider.setValue(20)
        slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        slider.setTickInterval(1)
        slider.valueChanged.connect(self.onTopKSliderChange)
        return slider

    def onInputModelFileButtonClicked(self) -> None:
        selected, _selected_filter = QtWidgets.QFileDialog.getOpenFileName(
            parent=self,
            caption="Open trained model file",
            directory=str(Path()),
            filter="*",
        )
        if selected:
            self.trained_model = selected
            self.inputModelFileLineEdit.setText(selected)

    def onInputVideoFolderButtonClicked(self) -> None:
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            parent=self, caption="Open video folder", directory=str(Path())
        )
        if selected:
            self.video_folder = selected
            self.inputVideoFileLineEdit.setText(selected)

    def onInputFileButtonClicked(self) -> None:
        selected, _selected_filter = QtWidgets.QFileDialog.getOpenFileName(
            parent=self, caption="Open config file", directory=str(Path()), filter="*"
        )
        if selected:
            self.config_file = selected
            self.inputFileLineEdit.setText(selected)

    def onOutDirButtonClicked(self) -> None:
        selected = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Directory")
        if selected:
            self.out_dir = selected
            self.outFileDirEdit.setText(selected)

    def onRadioButtonChecked(self) -> None:
        radio_btn = self.sender()
        if radio_btn is not None and radio_btn.isChecked():
            self.algo = radio_btn.text()
            if self.algo == "Detectron2":
                self.label2.hide()
                self.top_k_slider.hide()
                self.groupBoxModelFiles.show()
                self.groupBoxFiles.show()
                self.slider.show()
                self.label1.show()
            elif self.algo == "Predictions":
                self.top_k_slider.hide()
                self.groupBoxModelFiles.hide()
                self.label2.hide()
                self.slider.hide()
                self.label1.hide()
                self.groupBoxFiles.hide()

    def onTopKSliderChange(self) -> None:
        self.top_k = self.top_k_slider.value()
        self.label2.setText(f"You selected top {self.top_k} segmentations")

    def onSliderChange(self) -> None:
        self.score_threshold = self.slider.value() / 100
        self.label1.setText(f"You selected {self.score_threshold} as score threshold")

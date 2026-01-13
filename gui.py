import sys
from glob import glob
from pathlib import Path
from ui_mainwindow import Ui_MainWindow

from PySide6.QtWidgets import QApplication, QMainWindow, QSlider, QListWidget
from PySide6.QtCore import Qt
#QFileDialog, QLabel, QDialog
import pyqtgraph as pg
import numpy as np
import torch

import vae

pg.setConfigOption("background", (253, 244, 220))
pg.setConfigOption("foreground", 0.0)
pg.setConfigOptions(antialias=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
# device = 'cpu'

base_myocyte = torch.load("data/miocyt_tt_1000_epi_250Hz.pt", weights_only=True)[:, :1].to(device)

latent_dim = 8
features = 16
fn = f"checkpoints/vae_z{latent_dim}_f{features}_combo_decor_kl001.pth"
model = vae.VAE(latent_dim, features).to(device)
model.load_state_dict(torch.load(fn, map_location=device, weights_only=True))
model.eval()


class MainWindow(QMainWindow, Ui_MainWindow):

    def __init__(self):
        super().__init__()
        self.setupUi(self)

        self.lineWidth = 3

        self.myocyteView.showGrid(x=True, y=True)
        ax=self.myocyteView.getAxis("bottom")
        ax.setScale(4)        
        self.myocyteView.setLimits(yMin=0, yMax=1.1)
        self.myocyteView.enableAutoRange(axis='y', enable=False)
        self.myocyteView.enableAutoRange(axis='x', enable=False)
        self.myocyteView.setRange(yRange=(0, 1.1), xRange=(0, 250))


        self.pushButton.clicked.connect(self.encodeBase)
        self.pushButton_2.clicked.connect(self.randomize)

        vae_fnames = sorted(glob("checkpoints/vae*.pth"))
        if len(vae_fnames) > 0:
            self.comboBox.addItems(
                [f"{Path(m).stem}" for m in vae_fnames]
            )
            self.comboBox.setCurrentIndex(0)      
            self.comboBox.currentIndexChanged.connect(
                self.load_activation_model
            )
            self.load_activation_model()  

        self.sliders = []

        for i in range(latent_dim):
            slider = QSlider(Qt.Vertical)
            slider.setRange(-300, 300)
            slider.valueChanged.connect(self.sliderChanged)
            self.slidersLayout.addWidget(slider)
            self.sliders.append(slider)

        self.encodeBase()


    def load_activation_model(self):
        pass

    def sliderChanged(self):
        z = torch.zeros(1, latent_dim).to(device)
        for i in range(latent_dim):
            z[0,i] = self.sliders[i].value()/100.0
        with torch.no_grad():
            self.myocyte = model.dec(z).cpu().numpy()[0,0]
        self.updateView()

    def randomize(self):
        with torch.no_grad():
            z = torch.randn(1, latent_dim).to(device)
            self.myocyte = model.dec(z).cpu().numpy()[0,0]
        self.updateSliders(z)
        self.updateView()

    def encodeBase(self):
        with torch.no_grad():
            z, _ = model.enc(base_myocyte)
            self.myocyte = model.dec(z).cpu().numpy()[0,0]
        self.updateSliders(z)
        self.updateView()
        
    def updateView(self):
        if not hasattr(self, "curve"):  # safety on first call
            self.curve = self.myocyteView.plot(pen=pg.mkPen('k', width=self.lineWidth))
        self.curve.setData(self.myocyte)

    def updateSliders(self, z):
        for i in range(latent_dim):
            self.sliders[i].setValue(int(z[0,i].item()*100))

app = QApplication(sys.argv)
window = MainWindow()
window.show()
app.exec()

"""Render saved score arrays; does not run inference."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
from pathlib import Path
import csv
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont, QFontDatabase
import pyqtgraph as pg
import pyqtgraph.exporters
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
app=QApplication([])
QFontDatabase.addApplicationFont('C:/Windows/Fonts/arial.ttf')
app.setFont(QFont('Arial',10))
pg.setConfigOptions(background='w',foreground='k')
with (ROOT/'research/yamnet_extended/models/yamnet_extended_class_map.csv').open(encoding='utf-8-sig') as f:
    labels=[r['display_name'] for r in csv.DictReader(f)]
tasks=[(OUT/'youtube'/n/'all522.npz',OUT/'youtube'/n/'scores.png',n,offset,expected)
       for n,offset,expected in [('speech',0,[0]),('diesel',9965,[337,343]),('drone',0,[521]),('nature',283,[282,286,287,106,107])]]
tasks += [(p,p.with_name(p.name.replace('-all522.npz','-scores.png')),p.stem,0,[]) for p in OUT.glob('*-all522.npz')]
for path,destination,name,offset,expected in tasks:
    a=np.load(path)
    indices=sorted(set([521]+expected+np.argsort(-np.maximum(a['fp32'].max(0),a['int8'].max(0)))[:4].tolist()))
    chart=pg.GraphicsLayoutWidget()
    chart.resize(1100,230*len(indices))
    chart.addLabel(f'{name} | Blue: FP32; Orange: INT8; dotted: thresholds',color='k')
    chart.nextRow()
    for ci in indices:
        plot=chart.addPlot(title=f'{ci}: {labels[ci]}')
        plot.addLegend()
        plot.getAxis('left').setTickFont(QFont('Arial',10))
        plot.getAxis('bottom').setTickFont(QFont('Arial',10))
        for precision,color in [('fp32','#175ec2'),('int8','#cf6500')]:
            plot.plot(a['times'][:,1]+offset,a[precision][:,ci],pen=pg.mkPen(color,width=2),name=precision.upper())
            plot.addItem(pg.InfiniteLine(pos=float(a[precision+'_thresholds'][ci]),angle=0,
                         pen=pg.mkPen(color,style=pg.QtCore.Qt.PenStyle.DotLine)))
        plot.setYRange(-.02,1.02,padding=0)
        plot.setLabel('left','Score')
        plot.setLabel('bottom','Source time at window end (seconds)')
        plot.showGrid(x=True,y=True,alpha=.2)
        chart.nextRow()
    chart.show()
    app.processEvents()
    exporter=pg.exporters.ImageExporter(chart.scene())
    exporter.parameters()['width']=1400
    exporter.export(str(destination))
    chart.close()
print('Rendered',len(tasks),'charts')

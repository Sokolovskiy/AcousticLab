"""Render saved scores only, using an explicit installed font."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
from pathlib import Path
import csv
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont,QFontDatabase
import pyqtgraph as pg
import pyqtgraph.exporters
P=Path(__file__).resolve().parent
app=QApplication([])
QFontDatabase.addApplicationFont('C:/Windows/Fonts/arial.ttf')
app.setFont(QFont('Arial',10))
pg.setConfigOptions(background='w',foreground='k')
labels=list(csv.DictReader((P.parents[1]/'models/yamnet_class_map.csv').open(encoding='utf-8-sig')))
plan={'speech':['Speech','Music','Engine','Vehicle'],'diesel':['Engine','Idling','Vehicle','Speech'],
      'nature':['Water','Stream','Bird','Speech'],'motorcycle':['Motorcycle','Engine','Vehicle','Speech','Accelerating, revving, vroom']}
for name,classes in plan.items():
    data=np.load(P/f'{name}-scores.npz')
    chart=pg.GraphicsLayoutWidget();chart.resize(1200,235*len(classes))
    chart.addLabel(f'{name} | PCM windows 0.975s / hop 0.5s | dotted line: common 0.3');chart.nextRow()
    for cls in classes:
        ci=next(int(c['index']) for c in labels if c['display_name']==cls)
        plot=chart.addPlot(title=cls);plot.addLegend()
        for key,color in zip(['original_fp32','improved_int8','extended_fp32','extended_int8'],['#175ec2','#bd6100','#12834b','#bd2396']):
            plot.plot(data['times'][:,1],data[key][:,ci],pen=pg.mkPen(color,width=2),name=key)
        plot.addItem(pg.InfiniteLine(pos=.3,angle=0,pen=pg.mkPen('#777777',style=pg.QtCore.Qt.PenStyle.DotLine)))
        plot.setYRange(-.02,1.02,padding=0);plot.setLabel('left','Raw sigmoid score');plot.setLabel('bottom','Source window end, seconds');plot.showGrid(x=True,y=True,alpha=.2);chart.nextRow()
    chart.show();app.processEvents();exp=pg.exporters.ImageExporter(chart.scene());exp.parameters()['width']=1400;exp.export(str(P/f'{name}-scores.png'));chart.close()
print('Rendered four charts from saved scores')

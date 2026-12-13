"""Minimal event-preserving adapter for the existing blind annotation GUI."""
import copy
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'independent_audio_dataset_20261213'))
import annotate as legacy
from core import initial_annotation as legacy_initial
from core import export_reviews as legacy_export
sys.path.insert(0, str(HERE))


def initial_annotation(record):
    annotation = legacy_initial(record)
    annotation['events'] = copy.deepcopy(record['original_annotation'].get('events', []))
    annotation['provenance'] = 'Imported source annotations; not manually reviewed in AcousticLab'
    return annotation


legacy.initial_annotation = initial_annotation


def export_reviews(path, annotations, provenance=None):
    path = Path(path)
    if path.suffix.lower() == '.json':
        return legacy_export(path, annotations, provenance)
    provenance = provenance or {}
    fields = ['record_id','index','state','level','start','end','status','reviewer','comments',
              'event_provenance','source_label','source_annotation_provenance','source_manifest_sha256'] + list(provenance)
    with path.open('x',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for annotation in annotations.values():
            common = {key:annotation.get(key,'') for key in ('record_id','status','reviewer','comments',
                      'source_annotation_provenance','source_manifest_sha256')}
            common.update(provenance)
            for index,state in enumerate(annotation['clip_states']):
                writer.writerow(dict(common,index=index,state=state,level='clip'))
            for event in annotation['events']:
                writer.writerow(dict(common,**{key:event[key] for key in ('index','start','end','state')},level='event',
                                     event_provenance=event.get('provenance',''),source_label=event.get('source_label','')))


legacy.export_reviews = export_reviews
DATA = HERE/'v2' if (HERE/'v2/dataset-manifest.json').exists() else HERE


class AnnotationWindow(legacy.AnnotationWindow):
    def __init__(self, directory=DATA, **kwargs):
        super().__init__(directory=directory, **kwargs)

    def collect(self):
        annotation = super().collect()
        original = self.records[self.current]['original_annotation'].get('events', [])
        for event in annotation['events']:
            matched = next((row for row in original if all(row[key] == event[key] for key in ('index', 'start', 'end', 'state'))), None)
            event['provenance'] = matched.get('provenance') if matched else 'AcousticLab editor; review status and reviewer govern verification'
            event['source_label'] = matched.get('source_label','') if matched else ''
        annotation['source_manifest_sha256'] = self.manifest_hash
        annotation['source_annotation_provenance'] = self.records[self.current]['original_annotation']['provenance']
        return annotation


if __name__ == '__main__':
    app = legacy.QtWidgets.QApplication(sys.argv[:1])
    window = AnnotationWindow()
    window.show()
    sys.exit(app.exec())

"""Inspect actual serialized ESP-DL tensors without dumping parameter values."""
from collections import Counter
import numpy as np
from esp_ppq.parser.espdl import helper
from esp_ppq.parser.espdl.FlatBuffers.Dl.Model import Model
from common import HERE, read, sha, write


def main():
    descriptions = HERE / 'export-descriptions'
    descriptions.mkdir(exist_ok=True)
    for scheme in ['w8a8', 'w8a16', 'w16a16']:
        path = HERE / 'prepared' / f'espdl-{scheme}' / 'model.espdl'
        data = path.read_bytes()
        import struct
        assert data[:4] == b'EDL2'
        encrypted, length = struct.unpack('<II', data[4:12])
        assert encrypted == 0 and length == len(data) - 16
        payload = data[16:]
        graph = Model.GetRootAs(payload, 0).Graph()
        text = helper.printable_graph(payload, print_initializer_value=False, print_value_info=True)
        assert 'FLOAT' not in text and "quant_type = 'F32'" not in text
        (descriptions / f'{scheme}.info').write_text(text.rstrip() + '\n', encoding='utf-8', newline='\n')
        initializers = []
        for i in range(graph.InitializerLength()):
            tensor = graph.Initializer(i)
            initializers.append(dict(name=tensor.Name().decode(), dtype=int(tensor.DataType()),
                shape=tensor.DimsAsNumpy().tolist(), exponents=tensor.ExponentsAsNumpy().tolist()))
        nodes = [dict(name=graph.Node(i).Name().decode(), type=graph.Node(i).OpType().decode()) for i in range(graph.NodeLength())]
        write(HERE / f'binary-audit-{scheme}.json', dict(sha256=sha(path), bytes=len(data),
            initializers=initializers, nodes=nodes, operators=dict(Counter(n['type'] for n in nodes))))


if __name__ == '__main__':
    main()

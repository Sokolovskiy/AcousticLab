import io
import struct
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.evaluate_fsd50k import metrics, projection
from scripts import fsd50k_data
from scripts.audit_fsd50k import ap_from_ranking


def test_independent_ap_handles_score_ties():
    assert ap_from_ranking(np.array([1, 0, 1, 0]), np.array([.5, .5, .2, .2])) == .5


def test_multilabel_metrics_have_known_counts_and_average_precision():
    truth = [[1, 0], [0, 1], [1, 1]]
    scores = [[0.9, 0.7], [0.6, 0.8], [0.7, 0.3]]
    result = metrics(truth, scores, 0.5)
    assert result['micro'] == pytest.approx(dict(precision=3/5, recall=3/4, f1=2/3))
    assert result['AP'] == pytest.approx([1, 5/6])
    assert result['mAP'] == pytest.approx(11/12)
    # Unsupported classes must not create fabricated zero AP values.
    result = metrics(np.column_stack([truth, np.zeros(3)]), np.column_stack([scores, np.zeros(3)]), 0.5)
    assert result['AP'][-1] is None
    assert result['supported_classes'] == 2
    assert result['mAP'] == pytest.approx(11/12)


def test_projection_uses_mid_not_names_or_indices():
    a = SimpleNamespace(name='A', labels=[SimpleNamespace(mid='x', index=1), SimpleNamespace(mid='y', index=0)])
    b = SimpleNamespace(name='B', labels=[SimpleNamespace(mid='x', index=0)])
    common, indices, excluded = projection([['0', 'Same name', 'y'], ['1', 'Other name', 'x']], [a, b])
    assert [c['mid'] for c in common] == ['x']
    assert indices == [[1], [0]]
    assert excluded[0]['missing_from'] == ['B']


@pytest.mark.parametrize('zip64', [False, True])
def test_split_zip_reads_cross_volume_data_and_local_offsets(tmp_path, monkeypatch, zip64):
    buf = io.BytesIO()
    payloads = {'a.wav': bytes(range(256))*10, 'b.wav': b'last file'}
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in payloads.items():
            z.writestr(name, data)
    raw = bytearray(buf.getvalue())
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries = z.infolist()
        cd = z.start_dir
    cut = 100  # Inside the first compressed payload; second local header on disk 1.
    at = cd
    for entry in entries:
        assert raw[at:at+4] == b'PK\x01\x02'
        disk = int(entry.header_offset >= cut)
        struct.pack_into('<H', raw, at+34, disk)
        struct.pack_into('<L', raw, at+42, entry.header_offset-cut if disk else entry.header_offset)
        name_len, extra_len, comment_len = struct.unpack_from('<HHH', raw, at+28)
        at += 46+name_len+extra_len+comment_len
    assert raw[at:at+4] == b'PK\x05\x06'
    struct.pack_into('<HH', raw, at+4, 1, 1)
    struct.pack_into('<L', raw, at+16, cd-cut)
    if zip64:
        end64=struct.pack('<4sQHHLLQQQQ', b'PK\x06\x06',44,45,45,1,1,
                          len(entries),len(entries),at-cd,cd-cut)
        locator=struct.pack('<4sLQL',b'PK\x06\x07',1,at-cut,2)
        raw[at:at]=end64+locator
    (tmp_path/'FSD50K.eval_audio.z01').write_bytes(raw[:cut])
    (tmp_path/'FSD50K.eval_audio.zip').write_bytes(raw[cut:])
    monkeypatch.setattr(fsd50k_data, 'DATA', tmp_path)
    archive, stream = fsd50k_data.open_eval()
    try:
        assert {n:archive.read(n) for n in payloads} == payloads
    finally:
        archive.close()
        stream.close()

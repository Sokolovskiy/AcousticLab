import json,math
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('copies',[1,2])
def test_convolutional_head_is_float_equivalent_without_more_parameters(copies):
    pytest.importorskip('pyarrow')
    import tensorflow as tf
    from scripts.build_live_convhead_candidates import convolutional_head
    tf.keras.utils.set_random_seed(20261211)
    x=tf.keras.Input(batch_size=1,shape=(1024,))
    y=tf.keras.layers.Dense(521,activation='sigmoid')(x)
    reference=tf.keras.Model(x,y)
    candidate=convolutional_head(reference,copies)
    inputs=np.random.default_rng(42).normal(size=(1,1024)).astype(np.float32)
    np.testing.assert_allclose(reference(inputs).numpy(),candidate(inputs).numpy(),atol=2e-5,rtol=2e-5)
    assert reference.count_params()==candidate.count_params()


def test_embedded_raw_cutoff_matches_all_quantized_score_decisions():
    path=ROOT/'models/yamnet-live-improved-int8/deployment.json'
    if not path.exists():pytest.skip('Run the frozen candidate evaluation first')
    deployment=json.loads(path.read_text())
    scale,zero=deployment['output_quantization']
    raw=np.arange(-128,128,dtype=np.int16)
    scores=(raw.astype(np.float32)-zero)*scale
    expected=scores>=deployment['validated_threshold']
    actual=raw>=deployment['raw_int8_cutoff']
    np.testing.assert_array_equal(actual,expected)


def test_improved_artifact_has_integer_graph_and_preserved_native_interface():
    path=ROOT/'models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite'
    if not path.exists():pytest.skip('Build the compact INT8 artifact first')
    import tensorflow as tf
    from src.models.manager import sha256
    manifest=json.loads(path.with_suffix('.json').read_text())
    assert path.stat().st_size<=4200000
    assert sha256(path)==manifest['sha256']
    interpreter=tf.lite.Interpreter(model_path=str(path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    assert list(interpreter.get_input_details()[0]['shape'])==[1,96,64]
    assert list(interpreter.get_output_details()[0]['shape'])==[1,521]
    assert all(t['dtype'] not in (np.float32,np.float16,np.float64) for t in interpreter.get_tensor_details())
    assert all(o['op_name']!='DELEGATE' for o in interpreter._get_ops_details())

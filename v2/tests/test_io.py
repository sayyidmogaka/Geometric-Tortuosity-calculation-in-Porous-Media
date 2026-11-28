import io
import zipfile
import numpy as np
import pytest
from PIL import Image
from rock_tortuosity.io import load_mask, InputTooLarge

def png(a):
    stream = io.BytesIO(); Image.fromarray(a).save(stream, format="PNG")
    return stream.getvalue()

def test_stack_order_polarity_and_gaps(tmp_path):
    p = tmp_path / 'stack.zip'
    with zipfile.ZipFile(p, 'w') as z:
        for i in (2, 0, 1):
            z.writestr(f'im_{i:03}.png', png(np.full((4, 5), 255 if i == 1 else 0, np.uint8)))
    a = load_mask(p, 127)
    assert a.shape == (3, 4, 5) and a[1].all() and not a[0].any()
    np.testing.assert_array_equal(load_mask(p, 127, 'low'), ~a)
    with pytest.raises(InputTooLarge):
        load_mask(p, 127, max_voxels=10)
    with zipfile.ZipFile(p, 'w') as z:
        for i in (0, 2):
            z.writestr(f'im_{i:03}.png', png(np.zeros((4, 5), np.uint8)))
    with pytest.raises(ValueError, match='Missing'):
        load_mask(p, 127)

def test_npy_preflight_and_values(tmp_path):
    p = tmp_path / 'a.npy'; np.save(p, np.ones((5, 6)))
    assert load_mask(p).all()
    with pytest.raises(InputTooLarge):
        load_mask(p, max_voxels=29)
    np.save(p, np.array([{'bad': 1}], dtype=object))
    with pytest.raises(ValueError):
        load_mask(p)
    np.save(p, np.array([1., np.nan]))
    with pytest.raises(ValueError):
        load_mask(p)

def test_color_and_threshold(tmp_path):
    p = tmp_path / 'a.png'; Image.fromarray(np.ones((4, 5), np.uint8)*255).save(p)
    with pytest.raises(ValueError, match='threshold'):
        load_mask(p)
    assert load_mask(p, 127).all()
    Image.fromarray(np.zeros((4, 5, 3), np.uint8)).save(p)
    with pytest.raises(ValueError, match='grayscale'):
        load_mask(p)

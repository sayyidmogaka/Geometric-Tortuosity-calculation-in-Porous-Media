import numpy as np
import pytest
torch = pytest.importorskip('torch')
from rock_tortuosity.ml import TortuosityCNN, loss
from rock_tortuosity.training import synthetic_dataset, group_split, train

@pytest.mark.parametrize('ndim', [1,2,3])
def test_forward_backward_and_disconnected_loss(ndim):
    model = TortuosityCNN(ndim)
    x = torch.ones((2,1,*((5,)*ndim)))
    axis = torch.nn.functional.one_hot(torch.zeros(2,dtype=torch.long),ndim).float()
    pred=model(x,axis)
    value=loss(pred, torch.tensor([False,False]), torch.tensor([float('nan')]*2))
    assert torch.isfinite(value)
    value.backward()
    assert torch.all(pred['tortuosity']>=1)

def test_specimen_splits_and_training_roundtrip(tmp_path):
    groups=np.repeat(np.arange(20),3)
    splits=group_split(groups)
    assert len(set(np.concatenate(splits)))==60
    assert not set(groups[splits[0]]) & set(groups[splits[1]])
    assert not set(groups[splits[0]]) & set(groups[splits[2]])
    report=train(tmp_path, ndim=1, count=20, size=5, epochs=1)
    saved=torch.load(tmp_path/'model.pt',weights_only=True)
    m=TortuosityCNN(1); m.load_state_dict(saved['state_dict'])
    assert report['deployment_validated'] is False
    assert report['test']['specimen_count'] == 3

def test_reject_single_rock_patch_split():
    with pytest.raises(ValueError, match='independent'):
        group_split(np.zeros(100, int))

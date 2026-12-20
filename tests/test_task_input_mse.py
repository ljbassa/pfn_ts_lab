from copy import deepcopy
import torch
from test_fresh_optimization import debug_model, synthetic_batch
from pfn_ts.synthetic.optimization import full_target_backward


def test_selected_targets_use_full_input_and_original_mse():
    reference = debug_model().train()
    reference.set_backbone_policy('full')
    model = deepcopy(reference)
    batch = synthetic_batch(channels=10)
    ids = torch.tensor([[2,5,3,1,4,7,8,9],[0,9,3,1,8,5,6,2]])
    features, z, stats = reference.make_features(batch.inputs)
    error = reference.predict_normalized(features,z) - stats.normalize(batch.target)
    loss = error.gather(2,ids[:,None,:].expand(-1,5,-1)).square().mean()
    (loss/4).backward()
    value, audit = full_target_backward(model,batch,target_chunk_size=4,
                                        loss_divisor=4,target_ids=ids)
    assert audit['target_coverage']=='8/10'
    torch.testing.assert_close(torch.tensor(value),loss.detach())
    for a,b in zip(model.parameters(),reference.parameters()):
        torch.testing.assert_close(a.grad,b.grad,atol=1e-5,rtol=1e-4)

"""Small contracts for the chronological ModelOpt NVFP4 QAT experiment."""


def snapshot_state(model):
    import copy
    import torch
    return {name:value.detach().cpu().clone() if isinstance(value,torch.Tensor) else copy.deepcopy(value)
            for name,value in model.state_dict().items()}


def restore_state(model, saved):
    import torch
    model.load_state_dict(saved,strict=True)
    for name,value in model.state_dict().items():
        if isinstance(value,torch.Tensor) and not torch.equal(value.detach().cpu(),saved[name]):
            raise RuntimeError('inexact smoke restoration: '+name)


def freeze_calibration(model):
    from modelopt.torch.quantization.nn import TensorQuantizer
    result={'enabled':0,'disabled':0,'inventory':[]}
    for name,q in model.named_modules():
        if not isinstance(q,TensorQuantizer): continue
        q.disable_calib()
        # Do not re-enable quantizers excluded by the original PTQ recipe.
        if q.is_enabled:
            q.enable_quant(); result['enabled']+=1
        else: result['disabled']+=1
        result['inventory'].append({'name':name,'enabled':q.is_enabled,'fake_quant':q.fake_quant,
                                    'num_bits':q.num_bits,'block_sizes':q.block_sizes})
    return result

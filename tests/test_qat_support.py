import unittest
import torch
from modelopt.torch.quantization.nn import TensorQuantizer
from qat_support import snapshot_state, restore_state, freeze_calibration


class QATContracts(unittest.TestCase):
    def test_smoke_restore_preserves_parameters_and_buffers(self):
        model=torch.nn.Linear(16,16,bias=False).to(torch.bfloat16)
        model.register_buffer('quant_amax',torch.tensor(2.))
        identity=id(model.weight)
        saved=snapshot_state(model)
        initial=model.weight.detach().clone()
        with torch.no_grad(): model.weight.add_(1.); model.quant_amax.add_(7.)
        restore_state(model,saved)
        self.assertEqual(identity,id(model.weight))
        self.assertTrue(torch.equal(model.weight,initial))
        self.assertEqual(float(model.quant_amax),2.)

    def test_calibration_freezes_without_quantizing_exclusions(self):
        model=torch.nn.ModuleDict({name:TensorQuantizer(if_quant=True,if_calib=True)
                                   for name in ('weight_quantizer','input_quantizer','lm_head')})
        model['lm_head'].disable()
        result=freeze_calibration(model)
        self.assertEqual(result['enabled'],2)
        self.assertTrue(all(not q._if_calib for q in model.values()))
        self.assertTrue(all(model[name]._if_quant for name in ('weight_quantizer','input_quantizer')))
        self.assertFalse(model['lm_head'].is_enabled)


if __name__=='__main__': unittest.main()

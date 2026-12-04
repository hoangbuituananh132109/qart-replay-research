"""Unchanged QAT training, with an extra immutable pre-update snapshot."""
import sys
from pathlib import Path
import modelopt.torch.opt as mto
import qat_train
from qart.core import put_immutable,sha256


def train(folder):
    original=qat_train.freeze_calibration
    def freeze_and_save(model):
        inventory=original(model)
        target=folder/'checkpoints/step_0000';target.mkdir(parents=True,exist_ok=False)
        mto.save(model,target/'modelopt_model.pt')
        p=target/'modelopt_model.pt'
        put_immutable(target/'COMPLETE.json',{'step':0,'no_optimizer_update':True,
                      'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)}}})
        print('RECOVERY_INITIAL_SAVED',str(target),flush=True)
        return inventory
    qat_train.freeze_calibration=freeze_and_save
    try:qat_train.train(folder)
    finally:qat_train.freeze_calibration=original


if __name__=='__main__':train(Path(sys.argv[1]))

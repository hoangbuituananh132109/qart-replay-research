import copy
import unittest
from kl_eval_runner import validate_resume

class ResumeTests(unittest.TestCase):
    def data(self):
        train={'status':'TRAIN_COMPLETE','optimizer_steps':50,'consumed_records':1845,'completion_tokens':868424,
               'teacher_parameters_unchanged':True,'teacher_gradients_absent':True,
               'teacher_parameter_digest_before':'fixed','teacher_parameter_digest_after':'fixed',
               'frozen_calibration_digest':'same','export_dtype_counts':{'U8':196,'F8_E4M3':196}}
        fidelity={'status':'COMPLETE','clean_export':{'status':'PASS','parameter_equality':'bitwise','gpu_smoke_logit_error':0.}}
        return train,fidelity,{'frozen_calibration_digest':'same'}
    def test_accepts_only_complete_frozen_trained_artifacts(self):
        self.assertTrue(validate_resume(*self.data()))
    def test_rejects_missing_training_or_different_calibration(self):
        train,fidelity,baseline=self.data();train['optimizer_steps']=49
        with self.assertRaises(AssertionError):validate_resume(train,fidelity,baseline)
        train,fidelity,baseline=self.data();baseline['frozen_calibration_digest']='different'
        with self.assertRaises(AssertionError):validate_resume(train,fidelity,baseline)
    def test_rejects_changed_teacher_or_partial_bf16_export(self):
        train,fidelity,baseline=self.data();train['teacher_parameter_digest_after']='changed'
        with self.assertRaises(AssertionError):validate_resume(train,fidelity,baseline)
        train,fidelity,baseline=self.data();fidelity['status']='STARTED'
        with self.assertRaises(AssertionError):validate_resume(train,fidelity,baseline)

if __name__=='__main__':unittest.main()

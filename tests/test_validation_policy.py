import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from validation_policy import dataset_arguments,install_validation_policy


class ValidationPolicyTests(unittest.TestCase):
    def test_full_validation_does_not_change_training_or_callers_config(self):
        original={'validation_whole_utterance':True,'whole_utt':False,'shuffle':True,
                  'shuffle_args':{'shuffle_size':2500}}
        train=dataset_arguments(original,'train')
        val=dataset_arguments(original,'val')
        self.assertFalse(train['whole_utt'])
        self.assertTrue(train['shuffle'])
        self.assertTrue(val['whole_utt'])
        self.assertFalse(val['shuffle'])
        val['shuffle_args']['shuffle_size']=0
        self.assertEqual(original['shuffle_args']['shuffle_size'],2500)
        self.assertNotIn('validation_whole_utterance',val)

    def test_old_configs_keep_their_existing_behavior(self):
        original={'whole_utt':False,'shuffle':True}
        self.assertEqual(dataset_arguments(original,'val'),original)

    def test_trainer_wrapper_preserves_dataset_call_arguments(self):
        calls=[]
        trainer=SimpleNamespace(Dataset=lambda *a,**kw:calls.append((a,kw)))
        install_validation_policy(trainer)
        trainer.Dataset('raw','validation.list',{'validation_whole_utterance':True},
                        state='val',repeat_dataset=True,cues_yaml='cues.yaml')
        self.assertTrue(calls[0][0][2]['whole_utt'])
        self.assertEqual(calls[0][1],dict(state='val',repeat_dataset=True,cues_yaml='cues.yaml'))


if __name__=='__main__':unittest.main()

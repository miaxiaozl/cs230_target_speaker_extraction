"""Opt-in full-utterance validation while retaining random training crops."""
from copy import deepcopy


def dataset_arguments(configs,state):
    args=deepcopy(configs)
    enabled=args.pop('validation_whole_utterance',False)
    if state!='train' and enabled:
        args['whole_utt']=True
        args['shuffle']=False
    return args


def install_validation_policy(trainer):
    original=trainer.Dataset
    def dataset(data_type,data_list,configs,state='train',**kwargs):
        return original(data_type,data_list,dataset_arguments(configs,state),state=state,**kwargs)
    trainer.Dataset=dataset

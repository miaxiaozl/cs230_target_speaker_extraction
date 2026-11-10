"""CPU integration: strict warm-start, update, save/restore and window guard."""
from copy import deepcopy
import gc
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/wesep-real-tse'))
import torch
import yaml
from wesep.models import get_model
from training_policy import frozen_encoder_class
from frontend_policy import independent_window_class,save_project_checkpoint,validate_resume_frontend,frontend_settings


def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def main():
    torch.set_num_threads(4)
    config=yaml.safe_load((ROOT/'pretrained/spk_emb_causal_100/config.yaml').read_text())['model_args']['tse_model']
    config['speaker']['speaker_model']['speaker_encoder'].update(pretrained=None,freeze=True)
    native=torch.load(ROOT/'pretrained/spk_emb_causal_100/avg_model.pt',map_location='cpu',weights_only=True)['models'][0]
    cls=independent_window_class(frozen_encoder_class(get_model('TSE_BSRNN_SPK')))
    out=ROOT/'outputs/frontend_training_check';out.mkdir(parents=True,exist_ok=True)
    checks={}
    generator=torch.Generator().manual_seed(41)
    mix=torch.randn(2,1,4096,generator=generator)*0.05
    enrollment=torch.randn(2,1,16000,generator=generator)*0.05
    for window in [512,256]:
        cfg=deepcopy(config);cfg['frontend']=dict(fft_size=512,analysis_window=window,synthesis_window=window,hop_length=128)
        model=cls(cfg);model.load_state_dict(native,strict=True)
        checks[f'{window}_strict_warm_start']=same(model.state_dict(),native)
        encoder={k:v.clone() for k,v in model.spk_ft.encoder.state_dict().items()}
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=0.9)
        model.train();assert not model.spk_ft.encoder.training
        optimizer.zero_grad();loss=(model(mix,[enrollment])-mix).square().mean();loss.backward()
        checks[f'{window}_finite_gradients']=bool(torch.isfinite(loss)) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step();scheduler.step()
        checks[f'{window}_encoder_unchanged']=same(encoder,model.spk_ft.encoder.state_dict())
        path=out/f'window_{window}.pt'
        save_project_checkpoint([model],[optimizer],[scheduler],None,path)
        state=torch.load(path,map_location='cpu',weights_only=True)
        validate_resume_frontend([model],state)
        restored=cls(cfg);restored.load_state_dict(state['models'][0],strict=True)
        opt=torch.optim.Adam(restored.parameters(),lr=1e-4)
        sch=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=.9)
        opt.load_state_dict(state['optimizers'][0]);sch.load_state_dict(state['schedulers'][0])
        checks[f'{window}_model_restore']=same(restored.state_dict(),model.state_dict())
        checks[f'{window}_optimizer_restore']=same(opt.state_dict(),optimizer.state_dict())
        checks[f'{window}_scheduler_restore']=same(sch.state_dict(),scheduler.state_dict())
        wrong=deepcopy(cfg);wrong['frontend']['analysis_window']=256 if window==512 else 512
        wrong['frontend']['synthesis_window']=wrong['frontend']['analysis_window']
        other=cls(wrong)
        try:validate_resume_frontend([other],state)
        except ValueError:checks[f'{window}_wrong_window_rejected']=True
        else:checks[f'{window}_wrong_window_rejected']=False
        settings=frontend_settings(restored)
        checks[f'{window}_restored_frontend']=settings['analysis_window']==window and settings['fft_size']==512
        del model,restored,other,optimizer,opt,scheduler,sch,state
        gc.collect()
        # These local temporary optimizer checkpoints are no longer needed.
        path.unlink()
    report=dict(passed=all(checks.values()),checks=checks,torch=torch.__version__,device='cpu',
                scope='One synthetic optimizer step per window; serialization into a fresh model/optimizer object, not a new OS process or quality result')
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    if not report['passed']:raise RuntimeError('Frontend integration check failed')


if __name__=='__main__':main()

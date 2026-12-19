"""Learn the 1/6-second breaking and impact field from the Metal solver.
Run after probe --record /path. No files from Photos are used by the model.
"""
import argparse
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def conv(n, m, stride=1):
    return nn.Sequential(nn.Conv2d(n, m, 3, padding=1, stride=stride), nn.ReLU())


class Crest(nn.Module):
    def __init__(self):
        super().__init__()
        self.inlet = nn.Sequential(conv(8, 16), conv(16, 16))
        self.swell = nn.Sequential(conv(16, 32, 2), conv(32, 32), conv(32, 32),
                                   conv(32, 32), conv(32, 16))
        self.head = nn.Sequential(conv(32, 16), conv(16, 16), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        hi = self.inlet(x)
        lo = F.interpolate(self.swell(hi), scale_factor=2, mode='nearest')
        return torch.clamp(self.head(torch.cat([hi, lo], 1)), 0, 1)


def scores(pred, target):
    x = pred.flatten()
    y = target.flatten()
    mae = (x-y).abs().mean()
    rmse = (x-y).square().mean().sqrt()
    active = ((x>.20) & (y>.20)).float().sum()
    iou = active / (((x>.20) | (y>.20)).float().sum()+1e-6)
    return f'MAE {mae.item():.6f}  RMSE {rmse.item():.6f}  IoU {iou.item():.4f}'


def export(model, dest):
    import coremltools as ct
    x = torch.zeros(1, 8, 128, 128)
    model = model.eval().cpu()
    traced = torch.jit.trace(model, x)
    converted = ct.convert(traced, convert_to='mlprogram',
        inputs=[ct.TensorType(name='sea', shape=x.shape, dtype=np.float16)],
        outputs=[ct.TensorType(name='impact', dtype=np.float16)],
        compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS14,
        skip_model_load=True)
    converted.short_description = 'Ocean • 20-step impact forecast for the inner basin'
    converted.author = 'Ocean Lab'
    converted.save(str(dest / 'Crest.mlpackage'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--steps', type=int, default=6200)
    parser.add_argument('--convert-only', action='store_true')
    opt = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(4632)
    np.random.seed(4632)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = Crest()
    checkpoint=opt.folder/'crest.pt'
    if opt.convert_only:
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        export(model, opt.folder)
        return
    model.head[-1].bias.data.fill_(.10)
    model.to(device)
    def read(i):
        x = np.fromfile(opt.folder / f'sea{i}.f16', 'f2').reshape(-1,8,128,128)
        return torch.from_numpy(x).float()
    # All training frames come from eight continuous runs. Validation is a
    # separate wave phase, tide and amplitude, with no interleaved frames.
    series=[read(i) for i in range(8)]
    x=torch.cat([s[:-5] for s in series]).to(device)
    y=torch.cat([s[5:,7:8] for s in series]).to(device)
    del series
    # Sea 9 and 10 are untouched until the frozen model is scored.
    test=read(8)
    tx=test[:-5:4].to(device); ty=test[5::4,7:8]
    print(device,len(x), 'baseline persistence',scores(tx[:,7:8].cpu(),ty), flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0019,total_steps=opt.steps,pct_start=.075,cycle_momentum=False)
    start=time.monotonic()
    best=1.
    for step in range(1,opt.steps+1):
        ids=np.random.randint(0,len(x),size=7)
        ids=torch.tensor(ids,dtype=torch.long,device=device)
        xx=x.index_select(0,ids); yy=y.index_select(0,ids)
        optimizer.zero_grad(set_to_none=True)
        # Differentiable during training, saturated during inference.
        h=model.inlet(xx)
        low=F.interpolate(model.swell(h),scale_factor=2,mode='nearest')
        pred=model.head(torch.cat([h,low],1))
        diff=pred-yy
        loss=((diff.square()+.015*diff.abs())*(1+2.6*yy)).mean()
        loss.backward()
        optimizer.step();scheduler.step()
        if step in (1,50) or step%200==0 or step==opt.steps:
            with torch.no_grad():
                response=torch.cat([model(part).cpu() for part in tx.split(6)])
                error=(ty-response).square().mean().item()
                print(step,round(time.monotonic()-start,1),f'{loss.item():.7f}',scores(response,ty),flush=True)
                if error<best:
                    best=error
                    torch.save(model.state_dict(),checkpoint)
    model.cpu().load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    export(model,opt.folder)


if __name__=='__main__':
    main()

import torch
from torch import nn
import torch.nn.functional as F

class Detail(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.base = model
        self.refine = nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.SiLU(),
                                    nn.Conv2d(8,1,1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self,x):
        z = self.base(x)
        p = z.detach().sigmoid()
        gray = x.mean(1,keepdim=True)
        def hp(k):
            return gray-F.avg_pool2d(gray,k,1,k//2,count_include_pad=False)
        r = self.refine(torch.cat([hp(3),hp(7),2*p-1],1))
        return z + (4*p*(1-p))*torch.tanh(r)

def wrap(model,device):
    with torch.random.fork_rng(devices=[]):
        return Detail(model).to(device)

if __name__=='__main__':
    import argparse,sys,runpy,models
    original=models.build_MixerCSeg
    def build(args):
        m,c=original(args)
        d=wrap(m,args.device)
        print('Detail-v1 parameters:',sum(t.numel() for t in d.refine.parameters()))
        return d,c
    models.build_MixerCSeg=build
    if sys.argv[1]=='evaluate':
        sys.argv.pop(1)
        runpy.run_path('test.py',run_name='__main__')
    else:
        import main
        main.build_model=build
        args=argparse.ArgumentParser(parents=[main.get_args_parser()]).parse_args()
        if args.phase=='smoke':
            d,c=build(args)
            d.eval()
            x=torch.rand(1,3,512,512,device=args.device)*2-1
            y=torch.zeros_like(x[:,:1])
            y[:,:,50:400,100:103]=1
            with torch.no_grad(): ref=d.base(x)
            out=d(x)
            assert out.shape==y.shape
            torch.testing.assert_close(out,ref,atol=1e-5,rtol=1e-4)
            c(out,y).backward()
            g=d.refine[-1].weight.grad
            assert g.isfinite().all() and g.abs().sum()>0
            print('Detail-v1 GPU smoke PASS')
        else:
            main.main(args)

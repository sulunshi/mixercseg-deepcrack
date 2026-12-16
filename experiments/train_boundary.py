import argparse
import torch
import torch.nn.functional as F
import main as base

def edge(x):
    return F.max_pool2d(x,3,1,1)+F.max_pool2d(-x,3,1,1)

def boundary_loss(prob,y):
    a,b=edge(prob),edge(y)
    dims=(-2,-1)
    score=(2*(a*b).sum(dims)+1)/(a.sum(dims)+b.sum(dims)+1)
    return (1-score).mean()

class BoundaryLoss(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original=original
    def forward(self,z,y):
        ref=self.original(z,y)
        if not torch.is_grad_enabled() or not self.training:
            return ref
        return ref+0.2*boundary_loss(z.sigmoid(),y)

orig=base.build_model
def build(args):
    model,criterion=orig(args)
    y=torch.zeros(1,1,64,64,device=args.device)
    y[:,:,5:58,8:10]=1
    y[:,:,5:58,32:48]=1
    assert boundary_loss(y,y)==0 and boundary_loss(y.roll(3,-1),y)>0
    z=(y*2-1).requires_grad_()
    c=BoundaryLoss(criterion)
    g=torch.autograd.grad(c(z,y),z)[0]
    assert torch.isfinite(g).all()
    with torch.no_grad(): assert torch.equal(c(z,y),criterion(z,y))
    print('BS-v1 PASS: edge match, shift, finite gradient, validation unchanged')
    return model,c

if __name__=='__main__':
    args=argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model=build
    base.main(args)

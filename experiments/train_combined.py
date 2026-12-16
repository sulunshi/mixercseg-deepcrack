import argparse
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
import main as base

def weights(mask,alpha=0.75):
    # Estimate width on the skeleton; transfer it to foreground, not background.
    g=np.ascontiguousarray(mask>0.5)
    out=np.ones(g.shape,dtype=np.float32)
    if not g.any() or g.all(): return out
    s=skeletonize(g)
    if not s.any(): return out
    w=2*distance_transform_edt(g)
    ix=distance_transform_edt(~s,return_distances=False,return_indices=True)
    width=w[ix[0][g],ix[1][g]]
    out[g]+=alpha*np.clip((8-width)/4,0,1)
    return out

def edge(x):
    return F.max_pool2d(x,3,1,1)+F.max_pool2d(-x,3,1,1)

def boundary_loss(prob,y):
    a,b=edge(prob),edge(y)
    dims=(-2,-1)
    score=(2*(a*b).sum(dims)+1)/(a.sum(dims)+b.sum(dims)+1)
    return (1-score).mean()

class CombinedLoss(torch.nn.Module):
    def __init__(self,original):
        super().__init__()
        self.original=original
    def forward(self,z,y):
        if not torch.is_grad_enabled() or not self.training:
            return self.original(z,y)
        assert z.shape==y.shape and y.ndim==4 and y.shape[1]==1
        maps=np.stack([weights(m) for m in y.detach().cpu().numpy()[:,0]])
        w=torch.from_numpy(maps).to(z.device)[:,None]
        loss=F.binary_cross_entropy_with_logits(z,y,reduction='none')
        bce=(loss*w).sum()/w.sum()
        return 0.87*bce+0.13*self.original.dice_fn(z.sigmoid(),y)+0.2*boundary_loss(z.sigmoid(),y)

orig=base.build_model
def build(args):
    model,criterion=orig(args)
    y=torch.zeros(1,1,64,64,device=args.device)
    y[:,:,5:58,8:10]=1
    y[:,:,5:58,32:48]=1
    z=torch.zeros_like(y,requires_grad=True)
    a=weights(y[0,0].cpu().numpy())
    assert a[32,8]==1.75 and a[32,40]==1 and a[0,0]==1
    assert (weights(np.zeros((8,8)))==1).all()
    assert boundary_loss(y,y)==0 and boundary_loss(y.roll(3,-1),y)>0
    c=CombinedLoss(criterion)
    loss=c(z,y)
    grad=torch.autograd.grad(loss,z)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum()>0
    with torch.no_grad(): assert torch.equal(c(z,y),criterion(z,y))
    print('WB-v1 PASS: thin=1.75 wide=1 bg=1; finite gradients; validation loss unchanged')
    return model,c

if __name__=='__main__':
    args=argparse.ArgumentParser(parents=[base.get_args_parser()]).parse_args()
    base.build_model=build
    base.main(args)

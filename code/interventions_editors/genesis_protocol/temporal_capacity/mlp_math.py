"""Fixed 16->128->output MLP. Only receives the explicitly passed fit set; never accesses files or test labels."""
import numpy as np
import torch
from torch import nn
torch.set_num_threads(2)

def pad16(x):
    assert x.ndim==2 and x.shape[1]<=16
    return np.pad(np.asarray(x,dtype='float32'),((0,0),(0,16-x.shape[1])))

def fit_mlp(x,y,*,classification=False,seed=0,epochs=400):
    torch.manual_seed(seed)
    yy=np.asarray(y,dtype='float64');vector=yy.ndim==2
    yy=yy if vector else yy[:,None]
    mean=np.zeros(yy.shape[1]) if classification else yy.mean(0)
    scale=np.ones(yy.shape[1]) if classification else yy.std(0)
    scale[scale<1e-12]=1.
    target=torch.from_numpy(((yy-mean)/scale).astype('float32'))
    xx=torch.from_numpy(pad16(x))
    net=nn.Sequential(nn.Linear(16,128),nn.ReLU(),nn.Linear(128,yy.shape[1]))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    if classification:
        assert set(np.unique(yy))=={0.,1.}
        counts=np.bincount(yy[:,0].astype(int),minlength=2)
        weights=torch.tensor([len(yy)/(2*counts[int(v)]) for v in yy[:,0]],dtype=torch.float32)[:,None]
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True);p=net(xx)
        loss=(nn.functional.binary_cross_entropy_with_logits(p,target,reduction='none')*weights).mean() if classification else ((p-target)**2).mean()
        assert torch.isfinite(loss),'MLP loss is non-finite; stop instead of ignoring this task'
        loss.backward();opt.step()
    net.eval().requires_grad_(False)
    return dict(net=net,mean=mean,scale=scale,classification=classification,vector=vector,
                loss=float(loss.detach()),epochs=epochs,seed=seed)

@torch.inference_mode()
def predict(model,x):
    p=model['net'](torch.from_numpy(pad16(x)))
    if model['classification']:p=torch.sigmoid(p)
    p=p.numpy().astype('float64')*model['scale']+model['mean']
    return p if model['vector'] else p[:,0]

def parameters(model):
    return {k:v.detach().numpy().copy() for k,v in model['net'].state_dict().items()}

def load_parameters(params,mean,scale,classification,vector):
    net=nn.Sequential(nn.Linear(16,128),nn.ReLU(),nn.Linear(128,len(mean)))
    net.load_state_dict({k:torch.from_numpy(v) for k,v in params.items()},strict=True)
    net.eval().requires_grad_(False)
    return dict(net=net,mean=mean,scale=scale,classification=classification,vector=vector)

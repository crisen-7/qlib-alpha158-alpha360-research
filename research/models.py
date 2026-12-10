"""Independent MLP, residual MLP, GRU, LSTM, causal TCN and small Transformer regressors."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self,h,drop):
        super().__init__();self.net=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h*2),nn.GELU(),nn.Dropout(drop),nn.Linear(h*2,h),nn.Dropout(drop))
    def forward(self,x):return x+self.net(x)

class CausalBlock(nn.Module):
    def __init__(self,h,d,drop):
        super().__init__();self.pad=2*d
        self.a=nn.Conv1d(h,h,3,dilation=d);self.b=nn.Conv1d(h,h,3,dilation=d);self.drop=nn.Dropout(drop)
    def forward(self,x):
        y=self.drop(F.gelu(self.a(F.pad(x,(self.pad,0)))))
        y=self.drop(F.gelu(self.b(F.pad(y,(self.pad,0)))))
        return x+y

class Network(nn.Module):
    def __init__(self,kind,channels,length,hidden=64,drop=.1):
        super().__init__();self.kind=kind
        if kind in ['mlp','resmlp']:
            n=channels*length
            if kind=='mlp':self.core=nn.Sequential(nn.Flatten(),nn.Linear(n,hidden*2),nn.LayerNorm(hidden*2),nn.GELU(),nn.Dropout(drop),nn.Linear(hidden*2,hidden),nn.GELU())
            else:self.core=nn.Sequential(nn.Flatten(),nn.Linear(n,hidden),ResidualBlock(hidden,drop),ResidualBlock(hidden,drop))
        elif kind in ['gru','lstm']:
            self.core=({'gru':nn.GRU,'lstm':nn.LSTM}[kind])(channels,hidden,num_layers=1,batch_first=True)
        elif kind=='tcn':
            self.core=nn.Sequential(nn.Conv1d(channels,hidden,1),*[CausalBlock(hidden,d,drop) for d in [1,2,4,8,16]])
        elif kind=='transformer':
            self.project=nn.Linear(channels,hidden)
            pos=torch.arange(length)[:,None];freq=torch.exp(torch.arange(0,hidden,2)*(-math.log(10000.)/hidden))
            pe=torch.zeros(length,hidden);pe[:,0::2]=torch.sin(pos*freq);pe[:,1::2]=torch.cos(pos*freq)
            self.register_buffer('position',pe[None])
            self.core=nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden,4,hidden*2,drop,batch_first=True,activation='gelu'),2,enable_nested_tensor=False)
        else:raise ValueError(kind)
        self.head=nn.Sequential(nn.LayerNorm(hidden),nn.Dropout(drop),nn.Linear(hidden,1))
    def forward(self,x):
        if self.kind in ['mlp','resmlp']:h=self.core(x)
        elif self.kind in ['gru','lstm']:h=self.core(x)[0][:,-1]
        elif self.kind=='tcn':h=self.core(x.transpose(1,2))[:,:,-1]
        else:
            z=self.project(x)+self.position[:,:x.shape[1]]
            mask=torch.triu(torch.ones(x.shape[1],x.shape[1],device=x.device,dtype=torch.bool),diagonal=1)
            h=self.core(z,mask=mask)[:,-1]
        return self.head(h).squeeze(-1)

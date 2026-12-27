"""Established reconstruction baselines: convolutional VAE, f-AnoGAN-style
WGAN-GP + encoder, and Gaussian partial DDPM (AnoDDPM baseline).
All models expose forward(x) -> reconstruction in [0,1] at evaluation.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .dae import DAE

class Encoder(nn.Module):
    def __init__(self, size, latent, outputs=1):
        super().__init__()
        layers=[]
        c=1
        for d in (32,64,128,256):
            layers += [nn.Conv2d(c,d,4,2,1), nn.GroupNorm(8,d), nn.LeakyReLU(.2)]
            c=d
        self.features=nn.Sequential(*layers)
        self.head=nn.Linear(256*(size//16)**2, latent*outputs)
    def forward(self,x):
        return self.head(self.features(x).flatten(1))

class Generator(nn.Module):
    def __init__(self,size,latent):
        super().__init__()
        self.s=size//16
        self.fc=nn.Linear(latent,256*self.s**2)
        layers=[]
        for c,d in ((256,128),(128,64),(64,32)):
            layers += [nn.ConvTranspose2d(c,d,4,2,1),nn.GroupNorm(8,d),nn.ReLU()]
        self.net=nn.Sequential(*layers,nn.ConvTranspose2d(32,1,4,2,1),nn.Sigmoid())
    def forward(self,z):
        return self.net(self.fc(z).reshape(-1,256,self.s,self.s))

class VAE(nn.Module):
    def __init__(self,size=128,latent=128):
        super().__init__()
        self.encoder=Encoder(size,latent,2)
        self.decoder=Generator(size,latent)
    def forward(self,x):
        mu,_=self.encoder(x).chunk(2,1)
        return self.decoder(mu)
    def loss(self,x):
        mu,lv=self.encoder(x).chunk(2,1)
        lv=lv.clamp(-12,12)
        z=mu+torch.randn_like(mu)*(lv*.5).exp()
        return F.mse_loss(self.decoder(z),x)+.001*(-.5*(1+lv-mu.square()-lv.exp()).mean())

class GAN(nn.Module):
    def __init__(self,size=128,latent=128):
        super().__init__()
        self.latent=latent
        self.generator=Generator(size,latent)
        self.encoder=Encoder(size,latent)
        self.critic=Encoder(size,1)
    def forward(self,x):
        return self.generator(self.encoder(x))
    def encoder_loss(self,x):
        y=self(x)
        return F.l1_loss(y,x)+.1*F.mse_loss(self.critic.features(y),self.critic.features(x))
    def gan_step(self,x,gopt,dopt):
        for _ in range(5):
            dopt.zero_grad(set_to_none=True)
            z=torch.randn(len(x),self.latent,device=x.device)
            fake=self.generator(z).detach()
            a=torch.rand(len(x),1,1,1,device=x.device)
            mix=(a*x+(1-a)*fake).requires_grad_(True)
            grad=torch.autograd.grad(self.critic(mix).sum(),mix,create_graph=True)[0]
            loss=self.critic(fake).mean()-self.critic(x).mean()+10*(grad.flatten(1).norm(2,dim=1)-1).square().mean()
            loss.backward()
            dopt.step()
        gopt.zero_grad(set_to_none=True)
        loss=-self.critic(self.generator(torch.randn(len(x),self.latent,device=x.device))).mean()
        loss.backward()
        gopt.step()
        return float(loss.detach())

class Diffusion(nn.Module):
    def __init__(self,steps=1000,start=250):
        super().__init__()
        self.steps=steps
        self.start=start
        self.net=DAE(in_channels=2,base_ch=32)
        self.net.head=nn.Conv2d(32,1,1)
        beta=torch.linspace(.0001,.02,steps)
        self.register_buffer("beta",beta)
        self.register_buffer("abar",(1-beta).cumprod(0))
    def predict(self,x,t):
        time=(t.float()/self.steps).view(-1,1,1,1).expand_as(x)
        return self.net(torch.cat([x,time],1))
    def corrupt(self,x,t,noise):
        a=self.abar[t].view(-1,1,1,1)
        return a.sqrt()*x+(1-a).sqrt()*noise
    def loss(self,x):
        x=2*x-1
        t=torch.randint(self.steps,(len(x),),device=x.device)
        noise=torch.randn_like(x)
        return F.mse_loss(self.predict(self.corrupt(x,t,noise),t),noise)
    @torch.no_grad()
    def forward(self,x):
        # Fixed noise realization per image for repeatable scoring/localization.
        rng=torch.Generator(device=x.device).manual_seed(1234)
        noise=torch.randn((1,*x.shape[1:]),device=x.device,generator=rng).expand_as(x)
        t=torch.full((len(x),),self.start,device=x.device,dtype=torch.long)
        y=self.corrupt(2*x-1,t,noise)
        # Deterministic DDIM reverse process on a reduced timestep grid.
        times=torch.linspace(self.start,0,26).long().tolist()
        for i,k in enumerate(times):
            t.fill_(k)
            eps=self.predict(y,t)
            a=self.abar[k]
            clean=((y-(1-a).sqrt()*eps)/a.sqrt()).clamp(-1,1)
            if i+1<len(times):
                prev=self.abar[times[i+1]]
                y=prev.sqrt()*clean+(1-prev).sqrt()*eps
        return (clean+1)/2

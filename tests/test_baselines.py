import unittest
import torch
from tfm_ae.baselines import VAE, GAN, Diffusion

class BaselineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x=torch.rand(2,1,32,32)

    def test_vae(self):
        m=VAE(32,16)
        self.assertEqual(m(self.x).shape,self.x.shape)
        loss=m.loss(self.x)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_gan(self):
        m=GAN(32,16)
        g=torch.optim.Adam(m.generator.parameters())
        d=torch.optim.Adam(m.critic.parameters())
        m.gan_step(self.x,g,d)
        self.assertEqual(m(self.x).shape,self.x.shape)
        loss=m.encoder_loss(self.x)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_diffusion(self):
        m=Diffusion(steps=100,start=25)
        loss=m.loss(self.x)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        m.eval()
        y=m(self.x)
        self.assertEqual(y.shape,self.x.shape)
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.allclose(y,m(self.x)))
        self.assertTrue(torch.allclose(y[:1],m(self.x[:1]),atol=1e-5))

if __name__=="__main__":
    unittest.main()

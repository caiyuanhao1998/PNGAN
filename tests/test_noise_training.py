import unittest

import torch

from networks.smnet import PixelDiscriminator, SMNet
from train_noise_generator import relativistic_loss


class NoiseTrainingTests(unittest.TestCase):
    def test_relativistic_means_are_per_pixel(self):
        real = torch.tensor([[[[2., -1.]]], [[[0., 3.]]]])
        fake = torch.tensor([[[[-1., 2.]]], [[[1., -4.]]]], requires_grad=True)
        p_real = (real - fake.mean(0)).sigmoid()
        p_fake = (fake - real.mean(0)).sigmoid()
        d = -p_real.log().mean() - (1 - p_fake).log().mean()
        g = -(1 - p_real).log().mean() - p_fake.log().mean()
        self.assertTrue(torch.allclose(relativistic_loss(real, fake, False), d))
        actual = relativistic_loss(real, fake, True)
        self.assertTrue(torch.allclose(actual, g))
        self.assertTrue(torch.allclose(torch.autograd.grad(actual, fake)[0], torch.autograd.grad(g, fake)[0]))

    def test_generator_skip_and_pixel_score_shape(self):
        x = torch.rand(2, 3, 17, 23)
        with torch.no_grad():
            self.assertTrue(torch.equal(SMNet().eval()(x), x))
            self.assertEqual(PixelDiscriminator().eval()(x).shape, (2, 1, 17, 23))

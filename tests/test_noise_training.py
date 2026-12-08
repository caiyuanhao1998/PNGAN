import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from networks.blind_noise import BlindNoiseLevel, match_noise_level
from networks.smnet import PixelDiscriminator, SMNet
from networks.camera_smnet import CameraSMNet
from pngan.generation import exif_profile, generate_batch, predict
from train_camera_noise import phase_distance, phase_statistics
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

    def test_camera_profiles_strength_and_odd_tiles(self):
        keys = torch.tensor([[-1, 0], [4, 400], [4, 1600]])
        net = CameraSMNet(keys, bayer=True).eval()
        clean, white = torch.rand(1, 3, 15, 21), torch.randn(1, 3, 15, 21)
        inputs = torch.cat((clean, white), 1)
        with torch.no_grad():
            net.log_scale[2].add_(1.)
            self.assertEqual(net.resolve_profile('s6-800'), (1, 2, .5))
            self.assertTrue(torch.equal(net(inputs, strength=0), clean))
            weak, medium, strong = [net(inputs, net.resolve_profile('S6-{}'.format(i))) for i in (400,800,1600)]
            amplitudes = [(y-clean).abs().mean().item() for y in (weak,medium,strong)]
            self.assertLess(amplitudes[0], amplitudes[1])
            self.assertLess(amplitudes[1], amplitudes[2])
            full = predict(net, inputs, 4)
            tiled = predict(net, inputs, 4, tile_size=9, tile_context=32)
            self.assertTrue(torch.allclose(full, tiled, atol=1e-6))
            restored = CameraSMNet.from_state(net.state_dict()).eval()
            self.assertTrue(torch.equal(restored(inputs), net(inputs)))
            batch = inputs.expand(2,-1,-1,-1)
            selections = torch.tensor([[1.,1.,0.],[1.,2.,.5]])
            mixed = net(batch, selections)
            self.assertTrue(torch.allclose(mixed, torch.cat([weak,medium]), atol=2e-6))

    def test_batch_uses_each_photos_profile_and_seed_stream(self):
        model = CameraSMNet(torch.tensor([[-1, 0], [4, 400], [4, 1600]])).eval()
        clean = torch.full((2, 3, 11, 13), .5)
        leaf = torch.tensor([[-1]], dtype=torch.int32)
        blind = BlindNoiseLevel(dict(left=leaf, right=leaf, feature=leaf, threshold=torch.zeros(1, 1),
                                     value=torch.tensor([[13.]]).log()))
        profiles = [0, model.resolve_profile('S6-800')]
        device = torch.device('cpu')
        batch = generate_batch(model, clean, profiles, device, torch.Generator().manual_seed(5), blind)
        rng = torch.Generator().manual_seed(5)
        singles = [generate_batch(model, sample.unsqueeze(0), [profile], device, rng, blind)
                   for sample, profile in zip(clean, profiles)]
        self.assertTrue(torch.allclose(batch, torch.cat(singles), atol=2e-6))
        self.assertAlmostEqual(float((batch[0] - clean[0]).square().mean().sqrt() * 255.), 12., places=3)

    def test_camera_and_iso_from_photo_metadata(self):
        model = CameraSMNet(torch.tensor([[-1,0],[4,400],[4,1600]]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'test.jpg'
            picture = Image.new('RGB', (8,8))
            exif = picture.getexif()
            exif[272], exif[34855] = 'SM-G925F', 800
            picture.save(path, exif=exif.tobytes())
            self.assertEqual(exif_profile(path, model), (1,2,.5))
            picture.save(path)
            self.assertEqual(exif_profile(path, model), 0)

    def test_phase_distance_does_not_depend_on_crop_origin(self):
        x = torch.randn(2, 3, 32, 32)
        values = phase_statistics(x)
        shifted = torch.roll(values,(1,1),(-2,-1))
        self.assertTrue(torch.equal(phase_distance(values, shifted), torch.zeros(2)))

    def test_missing_exif_strength_on_small_images(self):
        leaf = torch.tensor([[-1]], dtype=torch.int32)
        fit = dict(left=leaf, right=leaf, feature=leaf, threshold=torch.zeros(1,1),
                   value=torch.tensor([[13.]]).log())
        clean = torch.full((2,3,3,5), .5)
        level = BlindNoiseLevel(fit).batch(clean)
        self.assertTrue(torch.allclose(level, torch.full((2,),12.)))
        noisy = clean + torch.linspace(-.12,.12,clean.numel()).reshape_as(clean)
        output = match_noise_level(clean,noisy,level)
        rms = (output-clean).square().mean((1,2,3)).sqrt()*255.
        self.assertTrue(torch.allclose(rms,level,atol=1e-5))

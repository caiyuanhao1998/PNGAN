import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import torch

from inference import add_input_noise, predict
from networks.PNGAN_model import Generator
from networks.Restormer_model import PixelUnshuffle2x
from pngan.weights import read_checkpoint
from utils import batch_SSIM, load_checkpoint


class InferenceTests(unittest.TestCase):
    @unittest.skipUnless(find_spec('safetensors'), 'SafeTensors is installed in the demo environment')
    def test_published_and_training_checkpoint_formats(self):
        from safetensors.torch import save_file

        weight = torch.arange(6).reshape(3, 2)
        with tempfile.TemporaryDirectory() as directory:
            published = Path(directory) / 'model.safetensors'
            training = Path(directory) / 'model.pt'
            save_file({'weight': weight}, str(published))
            torch.save({'state_dict': {'weight': weight}}, training)
            self.assertTrue(torch.equal(read_checkpoint(published)['weight'], weight))
            self.assertTrue(torch.equal(read_checkpoint(training)['state_dict']['weight'], weight))

    def test_restormer_pixel_unshuffle_channel_order(self):
        image = torch.arange(2 * 3 * 8 * 10).reshape(2, 3, 8, 10).float()
        restored = torch.nn.PixelShuffle(2)(PixelUnshuffle2x()(image))
        self.assertTrue(torch.equal(image, restored))

    def test_upstream_checkpoint_keys(self):
        model = torch.nn.Conv2d(3, 3, 1)
        state = {'module.' + k: v for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            for key in ('state_dict', 'params', 'modelG'):
                with self.subTest(key=key):
                    torch.save({key: state, 'epoch': 7}, path)
                    restored = torch.nn.Conv2d(3, 3, 1)
                    load_checkpoint(restored, path, key)
                    self.assertTrue(torch.equal(restored.weight, model.weight))
                    self.assertTrue(torch.equal(restored.bias, model.bias))

    def test_seeded_generation_and_partial_tiles(self):
        image = torch.full((3, 13, 17), 0.5)
        model = Generator(out_c=4).eval()
        for noise_model in ('gaussian', 'shot-read'):
            with self.subTest(noise_model=noise_model), torch.no_grad():
                first = add_input_noise(image, noise_model, 50, torch.Generator().manual_seed(9))
                repeat = add_input_noise(image, noise_model, 50, torch.Generator().manual_seed(9))
                self.assertTrue(torch.equal(first, repeat))
                self.assertFalse(torch.equal(first, image))
                result = predict(model, first.unsqueeze(0), multiple=4, tile_size=16)
                self.assertEqual(result.shape, (1, 3, 13, 17))
                self.assertTrue(torch.isfinite(result).all().item())

    def test_cpu_ssim_preserves_image_for_saving(self):
        image = torch.rand(1, 3, 13, 17)
        original = image.clone()
        self.assertAlmostEqual(float(batch_SSIM(image, original.clone())), 1.)
        self.assertTrue(torch.equal(original, image))

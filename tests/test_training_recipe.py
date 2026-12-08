import hashlib
import json
import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from training.prepare_sidd import prepare
from training.train import train


class TrainingRecipeTests(unittest.TestCase):
    def test_local_crop_coordinates_and_partial_pair_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = '0001_001_S6_00100_00060_3200_L'
            folder = root / 'raw' / capture
            folder.mkdir(parents=True)
            clean = np.random.RandomState(3).randint(0, 180, (180, 200, 3)).astype(np.uint8)
            for kind, data in [('GT', clean), ('NOISY', clean + 20)]:
                Image.fromarray(data).save(folder / ('0001_{}_SRGB_010.PNG'.format(kind)))
            output = root / 'prepared'
            prepare(root / 'raw', output, 2)
            key = 'raw/train/{}/0001_GT_SRGB_010.PNG'.format(capture)
            manifest = json.loads((output / 'training_sources.json').read_text())
            self.assertEqual(manifest['clean_files'], [key])
            rng = random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big'))
            for i in range(24):
                x, y = rng.randrange(41), rng.randrange(21)
                name = '0001_GT_SRGB_010-{:02d}.png'.format(i)
                with Image.open(output / 'train/groundtruth' / name) as gt:
                    np.testing.assert_array_equal(np.asarray(gt), clean[y:y+160, x:x+160])
            shot = output / 'train/input' / name
            shot.unlink()
            prepare(root / 'raw', output, 1)
            with Image.open(shot) as recovered:
                np.testing.assert_array_equal(np.asarray(recovered), clean[y:y+160, x:x+160] + 20)

    def test_release_schedule_and_selective_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keys = ['raw/train/0001_001_S6_00100/0001_GT_SRGB_010.PNG',
                    'raw/train/0044_002_IP_00100/0044_GT_SRGB_011.PNG']
            (root / 'training_sources.json').write_text(json.dumps(dict(clean_files=keys, crops_per_frame=1)))
            for kind in ('groundtruth', 'input'):
                folder = root / 'train' / kind
                folder.mkdir(parents=True)
                for key in keys:
                    (folder / (Path(key).stem + '-00.png')).touch()
            output = root / 'run'
            camera = output / 'camera'
            camera.mkdir(parents=True)
            (camera / 'training.pt').touch()
            args = Namespace(data=root, output=output, device='cuda:0', workers=2,
                             ridnet_weights=root / 'ridnet.pt', smoke_test=False)
            with mock.patch('training.train.run') as invoke:
                train(args)
            smnet, camera_call, bayer, fit = [c[0] for c in invoke.call_args_list]
            self.assertEqual(smnet[smnet.index('--steps') + 1], 4000)
            self.assertNotIn('--resume', smnet)
            self.assertEqual(camera_call[camera_call.index('--steps') + 1], 8000)
            self.assertEqual(camera_call[camera_call.index('--stop-after') + 1], 4000)
            self.assertEqual(camera_call[camera_call.index('--resume') + 1], camera / 'training.pt')
            self.assertIn('--amp', camera_call)
            self.assertEqual(bayer[bayer.index('--init') + 1], camera / 'generator.pt')
            self.assertEqual(bayer[bayer.index('--steps') + 1], 6000)
            self.assertIn('--bayer', bayer)
            self.assertEqual(fit[fit.index('--base') + 1], output / 'bayer/generator.pt')
            self.assertEqual(fit[fit.index('--output') + 1], output / 'generator.pt')

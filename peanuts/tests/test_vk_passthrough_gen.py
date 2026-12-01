#!/usr/bin/env python3
# PEANUTS: dm/gfx/vk_android/hle_vk_pass.inc is what dm/gfx/tools/vk_passthrough_gen.py writes from the Vulkan headers (regenerate it after a change to
# either), and every function the generator leaves to hle_vk_android.c is defined and registered there
import re, subprocess, sys, unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GEN = REPO / 'dm/gfx/tools/vk_passthrough_gen.py'
LAYER = REPO / 'dm/gfx/vk_android/hle_vk_android.c'


class PassthroughGen(unittest.TestCase):
    def test_inc_is_current(self):
        r = subprocess.run([sys.executable, str(GEN), '--check'])
        self.assertEqual(r.returncode, 0, 'hle_vk_pass.inc is stale: run python3 dm/gfx/tools/vk_passthrough_gen.py')

    def test_hand_written_ones_are_registered(self):
        src = GEN.read_text()
        hand = set(re.findall(r"'(vk\w+)'", src[src.index('HAND = {'):src.index('}', src.index('HAND = {'))]))
        layer = LAYER.read_text()
        for name in sorted(hand):
            with self.subTest(name=name):
                self.assertRegex(layer, r'VK_REG(_BIG)?\(%s\)' % name, f'{name} is left to hle_vk_android.c but not registered there')


if __name__ == '__main__':
    unittest.main()

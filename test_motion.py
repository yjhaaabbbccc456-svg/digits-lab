"""无需渲染字体就能检查 README 的所有动画帧、数据和链接。"""
import re
import unittest
from pathlib import Path
try:
    from PIL import Image
except ImportError:
    Image = None

ROOT = Path(__file__).resolve().parent


class ReadmeTests(unittest.TestCase):
    def test_local_links(self):
        for file in (ROOT/'README.md', ROOT/'docs/motion/README.md'):
            data = file.read_text(encoding='utf-8')
            paths = re.findall(r'\]\(([^)]+)\)',data)+re.findall(r'src(?:set)?="([^"]+)"',data)
            for path in paths:
                if not path.startswith(('http:', 'https:', '#')):
                    self.assertTrue((file.parent / path.split('#')[0]).is_file(),path)
        readme = (ROOT/'README.md').read_text(encoding='utf-8')
        for name in ('shift-vote','exact-search'):
            self.assertIn('srcset="docs/motion/'+name+'.png"',readme)
            self.assertIn('src="docs/motion/'+name+'.webp"',readme)
        for ext in ('png', 'webp'):
            self.assertIn('docs/intro.'+ext, readme)
        self.assertEqual(readme.count('prefers-reduced-motion: reduce'),3)


@unittest.skipIf(Image is None,'安装 requirements-motion.txt 后可解码动画')
class AnimationTests(unittest.TestCase):
    def test_votes(self):
        import motion
        motion.check_data()
        self.assertEqual([motion.scene(140, pos,'basic')[1] for pos in ('left','orig','right')],[2,0,6])
        self.assertEqual([motion.scene(140, pos,'axial')[1] for pos in ('left','orig','right')],[0,0,0])
        self.assertEqual([motion.scene(966,'orig',key)[1] for key in ('short','full')],[9,4])

    def test_decoding(self):
        import motion
        for name, _, seconds in motion.CLIPS:
            with Image.open(motion.MEDIA/f'{name}.webp') as im, Image.open(motion.MEDIA/f'{name}.png') as ref:
                self.assertTrue(im.is_animated)
                self.assertEqual(im.info['loop'],0)
                self.assertEqual(im.size,(1200,600))
                self.assertGreater(im.n_frames,40)
                self.assertEqual(im.convert('RGB').tobytes(),ref.convert('RGB').tobytes())
                duration = 0
                for index in range(im.n_frames):
                    im.seek(index)
                    im.load()
                    duration += im.info['duration']
                self.assertEqual(duration,round(seconds*1000))


if __name__=='__main__':
    unittest.main()

"""核对采集端提供的样本协议。"""
import unittest

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(numpy.all(tensors["pose"][0,3:] == -tensors["pose"][1,3:]))
        self.assertTrue(len(events["allowed"]["both"]) != len(events["allowed"]["positive"]))
        self.assertTrue(numpy.allclose(numpy.linalg.norm(tensors["symmetric"],axis=1),1))

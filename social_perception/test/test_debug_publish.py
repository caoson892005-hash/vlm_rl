"""Keep optional camera debug work out of the live perception path."""

import importlib.util
from collections import deque
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from std_msgs.msg import Header
from sensor_msgs.msg import Image


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'social_vlm_perception.py'
SPEC = importlib.util.spec_from_file_location('perception_debug_under_test', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class CapturedPublisher:
    def __init__(self, subscribers):
        self.subscribers = subscribers
        self.messages = []

    def get_subscription_count(self):
        return self.subscribers

    def publish(self, message):
        self.messages.append(message)


class DebugPublishTest(unittest.TestCase):
    def test_image_message_preserves_bgr_pixels(self):
        pixels = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
        header = Header()

        message = MODULE.SocialVlmPerception.cv_image_message(pixels, header)

        self.assertEqual((message.width, message.height, message.step),
                         (2, 1, 6))
        self.assertEqual(message.encoding, 'bgr8')
        self.assertEqual(message.header, header)
        self.assertEqual(bytes(message.data), pixels.tobytes())

    def test_depth_visualization_is_lazy_but_available_to_subscribers(self):
        publisher = CapturedPublisher(subscribers=0)
        node = SimpleNamespace(
            depth_visual_pub=publisher,
            min_depth=0.2,
            max_depth=12.0,
            cv_image_message=MODULE.SocialVlmPerception.cv_image_message,
        )
        depth = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        header = Header()

        with patch.object(MODULE.np, 'percentile', side_effect=AssertionError):
            MODULE.SocialVlmPerception.publish_depth_visualization(
                node, depth, header)
        self.assertEqual(publisher.messages, [])

        publisher.subscribers = 1
        MODULE.SocialVlmPerception.publish_depth_visualization(
            node, depth, header)
        self.assertEqual(len(publisher.messages), 1)
        image = publisher.messages[0]
        self.assertEqual((image.width, image.height, image.encoding),
                         (2, 2, 'bgr8'))
        self.assertEqual(image.header, header)

    def test_raw_depth_is_buffered_even_without_a_recorder(self):
        publisher = CapturedPublisher(subscribers=0)
        node = SimpleNamespace(
            depth_raw_pub=publisher,
            sensor_lock=threading.Lock(),
            depth_buffer=deque(maxlen=2),
            depth_msg=None,
            depth_frames=0,
        )
        first = Image()
        second = Image()

        MODULE.SocialVlmPerception.depth_callback(node, first)
        self.assertIs(node.depth_msg, first)
        self.assertEqual(list(node.depth_buffer), [first])
        self.assertEqual(node.depth_frames, 1)
        self.assertEqual(publisher.messages, [])

        publisher.subscribers = 1
        MODULE.SocialVlmPerception.depth_callback(node, second)
        self.assertEqual(publisher.messages, [second])
        self.assertEqual(list(node.depth_buffer), [first, second])
        self.assertEqual(node.depth_frames, 2)


if __name__ == '__main__':
    unittest.main()

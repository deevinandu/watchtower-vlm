"""Integration test: start the real watchtower.launch.py with a model that cannot load.

This exercises the installed launch file, YAML + launch-argument parameters, every
external interface, and the fail-safe path, without downloading or loading a model.
"""

import json
import os
import time
import unittest

from ament_index_python.packages import get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
import launch
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import pytest
from rcl_interfaces.srv import GetParameters
import rclpy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

TIMEOUT = 20.0
FRAME = Image(height=4, width=4, encoding='rgb8', step=12, data=bytes(48))


@pytest.mark.launch_test
def generate_test_description():
    launch_file = os.path.join(
        get_package_share_directory('watchtower_vlm'), 'launch', 'watchtower.launch.py')
    return launch.LaunchDescription([
        SetEnvironmentVariable('HF_HUB_OFFLINE', '1'),  # fail fast, never touch the network
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(launch_file),
            launch_arguments={'model_path': '/nonexistent/moondream',
                              'confidence_threshold': '0.7'}.items()),
        launch_testing.actions.ReadyToTest(),
    ])


class TestWatchtowerLaunch(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('launch_test_probe')

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def spin_until(self, predicate, timeout=TIMEOUT, tick=None):
        deadline = time.time() + timeout
        while not predicate() and time.time() < deadline:
            if tick:
                tick()
            rclpy.spin_once(self.node, timeout_sec=0.1)
        return predicate()

    def call(self, srv_type, name, request):
        client = self.node.create_client(srv_type, name)
        self.assertTrue(client.wait_for_service(timeout_sec=TIMEOUT), f'{name} not available')
        future = client.call_async(request)
        self.assertTrue(self.spin_until(future.done), f'{name} did not respond')
        return future.result()

    def test_parameters_from_yaml_and_launch_args(self):
        names = ['clear_frames', 'confidence_threshold', 'prompts', 'backend', 'model_path']
        values = self.call(GetParameters, '/watchtower_vlm/get_parameters',
                           GetParameters.Request(names=names)).values
        params = dict(zip(names, values))
        self.assertEqual(params['clear_frames'].integer_value, 3)               # from YAML
        self.assertAlmostEqual(params['confidence_threshold'].double_value, 0.7)  # launch arg
        self.assertEqual(len(params['prompts'].string_array_value), 1)
        self.assertEqual(params['backend'].string_value, 'transformers')
        self.assertEqual(params['model_path'].string_value, '/nonexistent/moondream')

    def test_fail_safe_status_and_diagnostics(self):
        e_stops, statuses, diagnostics = [], [], []
        self.node.create_subscription(Bool, '/watchtower/e_stop', e_stops.append, 10)
        self.node.create_subscription(String, '/watchtower_vlm/status', statuses.append, 10)
        self.node.create_subscription(DiagnosticArray, '/diagnostics', diagnostics.append, 10)
        frames = self.node.create_publisher(Image, '/camera/image_raw', 10)

        def model_failed():
            return any(json.loads(m.data)['model_failed'] for m in statuses)

        self.assertTrue(self.spin_until(model_failed, tick=lambda: frames.publish(FRAME)),
                        'status never reported the model failure')
        self.assertTrue(e_stops and all(m.data for m in e_stops), 'E-Stop not asserted')

        def failed_diagnostic():
            return any(s.level == DiagnosticStatus.ERROR and s.message == 'VLM failed to load'
                       for d in diagnostics for s in d.status)

        self.assertTrue(self.spin_until(failed_diagnostic, tick=lambda: frames.publish(FRAME)))

    def test_reset_refused_while_model_unavailable(self):
        def failed():
            response = self.call(Trigger, '/watchtower_vlm/reset', Trigger.Request())
            return not response.success and 'unavailable' in response.message

        # The model fails to load a couple of seconds after start; until then reset succeeds.
        self.assertTrue(self.spin_until(failed, tick=None), 'reset was not refused')


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):

    def test_clean_exit(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])

"""
Unit tests for world state module.
"""

import unittest
import numpy as np
import tempfile
import os

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from world_state import (
    WorldState, ObjectState, Relation, Pose, BBox3D,
    RelationType, ObjectStateType, PhysicalAttributes
)


class TestPose(unittest.TestCase):
    def test_pose_creation(self):
        pose = Pose(position=[1, 2, 3], orientation=[0, 0, 0, 1])
        self.assertTrue(np.allclose(pose.position, [1, 2, 3]))
        self.assertTrue(np.allclose(pose.orientation, [0, 0, 0, 1]))

    def test_pose_distance(self):
        pose1 = Pose(position=[0, 0, 0])
        pose2 = Pose(position=[3, 4, 0])
        self.assertAlmostEqual(pose1.distance_to(pose2), 5.0)

    def test_pose_serialization(self):
        pose = Pose(position=[1, 2, 3], orientation=[0, 0, 0, 1])
        data = pose.to_dict()
        pose2 = Pose.from_dict(data)
        self.assertTrue(np.allclose(pose.position, pose2.position))
        self.assertTrue(np.allclose(pose.orientation, pose2.orientation))


class TestBBox3D(unittest.TestCase):
    def test_bbox_creation(self):
        bbox = BBox3D(min_bounds=[0, 0, 0], max_bounds=[1, 1, 1])
        self.assertTrue(np.allclose(bbox.center, [0.5, 0.5, 0.5]))
        self.assertTrue(np.allclose(bbox.size, [1, 1, 1]))
        self.assertEqual(bbox.volume, 1.0)

    def test_bbox_contains(self):
        bbox = BBox3D(min_bounds=[0, 0, 0], max_bounds=[1, 1, 1])
        self.assertTrue(bbox.contains_point(np.array([0.5, 0.5, 0.5])))
        self.assertFalse(bbox.contains_point(np.array([2, 2, 2])))

    def test_bbox_intersection(self):
        bbox1 = BBox3D(min_bounds=[0, 0, 0], max_bounds=[1, 1, 1])
        bbox2 = BBox3D(min_bounds=[0.5, 0.5, 0.5], max_bounds=[1.5, 1.5, 1.5])
        bbox3 = BBox3D(min_bounds=[2, 2, 2], max_bounds=[3, 3, 3])

        self.assertTrue(bbox1.intersects(bbox2))
        self.assertFalse(bbox1.intersects(bbox3))


class TestObjectState(unittest.TestCase):
    def test_object_creation(self):
        obj = ObjectState(
            id="obj1",
            name="test_object",
            object_type="container",
            pose=Pose(position=[1, 2, 3]),
            state=ObjectStateType.STATIC
        )
        self.assertEqual(obj.id, "obj1")
        self.assertEqual(obj.object_type, "container")

    def test_object_copy(self):
        obj = ObjectState(
            id="obj1",
            name="test_object",
            object_type="container",
            pose=Pose(position=[1, 2, 3])
        )
        obj_copy = obj.copy()
        self.assertEqual(obj.id, obj_copy.id)
        obj_copy.pose.position[0] = 10
        self.assertNotEqual(obj.pose.position[0], obj_copy.pose.position[0])


class TestWorldState(unittest.TestCase):
    def setUp(self):
        self.state = WorldState(scene_name="test_scene")

        # Add some objects
        self.obj1 = ObjectState(
            id="obj1",
            name="cup",
            object_type="container",
            pose=Pose(position=[1, 0, 0])
        )
        self.obj2 = ObjectState(
            id="obj2",
            name="table",
            object_type="surface",
            pose=Pose(position=[0, 0, 0])
        )

        self.state.add_object(self.obj1)
        self.state.add_object(self.obj2)

        # Add relation
        self.rel = Relation(
            type=RelationType.ON,
            subject_id="obj1",
            object_id="obj2"
        )
        self.state.add_relation(self.rel)

    def test_add_remove_object(self):
        self.assertIn("obj1", self.state.objects)
        self.state.remove_object("obj1")
        self.assertNotIn("obj1", self.state.objects)

    def test_get_relations(self):
        relations = self.state.get_relations_involving("obj1")
        self.assertEqual(len(relations), 2)  # ON and its inverse

    def test_state_diff(self):
        new_state = self.state.copy()
        new_state.objects["obj1"].pose.position[0] = 2

        diff = self.state.compute_diff(new_state)
        self.assertIn("obj1", diff.object_changes)

    def test_apply_diff(self):
        new_state = self.state.copy()
        new_state.objects["obj1"].pose.position[0] = 2

        diff = self.state.compute_diff(new_state)
        restored = self.state.apply_diff(diff)

        self.assertAlmostEqual(
            restored.objects["obj1"].pose.position[0],
            2.0
        )

    def test_serialization(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            filepath = f.name

        try:
            self.state.save(filepath)
            loaded_state = WorldState.load(filepath)

            self.assertEqual(loaded_state.scene_name, self.state.scene_name)
            self.assertEqual(len(loaded_state.objects), len(self.state.objects))
        finally:
            os.unlink(filepath)


if __name__ == '__main__':
    unittest.main()

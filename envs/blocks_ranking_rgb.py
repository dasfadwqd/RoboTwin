from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np


class blocks_ranking_rgb(Base_Task):

    def setup_demo(self, **kwags):
        # Move robot to right side of table, facing left
        kwags["right_embodiment_config"]["robot_pose"] = [[0.38, 0, 0, 0, 0, 0, 1]]
        kwags["left_embodiment_config"]["robot_pose"] = [[0.38, 0, 0, 0, 0, 0, 1]]
        # Move head camera to left side
        for cam in kwags["left_embodiment_config"]["static_camera_list"]:
            if cam["name"] == "head_camera":
                cam["position"] = [-0.45, 0, 1.4]
        super()._init_task_env_(**kwags)

    def load_actors(self):
        while True:
            block_pose_lst = []
            for i in range(3):
                block_pose = rand_pose(
                    xlim=[0.02, 0.30],
                    ylim=[-0.15, 0.15],
                    zlim=[0.765],
                    qpos=[1, 0, 0, 0],
                    rotate_rand=True,
                    rotate_lim=[0, 0, 0.75],
                )

                def check_block_pose(block_pose):
                    for j in range(len(block_pose_lst)):
                        if (np.sum(pow(block_pose.p[:2] - block_pose_lst[j].p[:2], 2)) < 0.01):
                            return False
                    return True

                while not check_block_pose(block_pose):
                    block_pose = rand_pose(
                        xlim=[0.02, 0.30],
                        ylim=[-0.15, 0.15],
                        zlim=[0.765],
                        qpos=[1, 0, 0, 0],
                        rotate_rand=True,
                        rotate_lim=[0, 0, 0.75],
                    )
                block_pose_lst.append(deepcopy(block_pose))
            eps = [0.12, 0.03]
            block1_pose = block_pose_lst[0].p
            block2_pose = block_pose_lst[1].p
            block3_pose = block_pose_lst[2].p
            if (np.all(abs(block1_pose[:2] - block2_pose[:2]) < eps)
                    and np.all(abs(block2_pose[:2] - block3_pose[:2]) < eps) and block1_pose[0] < block2_pose[0]
                    and block2_pose[0] < block3_pose[0]):
                continue
            else:
                break

        size = np.random.uniform(0.015, 0.025)
        half_size = (size, size, size)
        self.block1 = create_box(
            scene=self,
            pose=block_pose_lst[0],
            half_size=half_size,
            color=(1, 0, 0),
            name="box",
        )
        self.block2 = create_box(
            scene=self,
            pose=block_pose_lst[1],
            half_size=half_size,
            color=(0, 1, 0),
            name="box",
        )
        self.block3 = create_box(
            scene=self,
            pose=block_pose_lst[2],
            half_size=half_size,
            color=(0, 0, 1),
            name="box",
        )

        self.add_prohibit_area(self.block1, padding=0.05)
        self.add_prohibit_area(self.block2, padding=0.05)
        self.add_prohibit_area(self.block3, padding=0.05)

        self.prohibited_area.append([0.01, -0.17, 0.32, 0.17])

        # Generate random y position for all blocks (centered on arm y=0)
        y_pose = np.random.uniform(-0.15, 0.15)

        # Define target poses for each block — arranged left-to-right on the right side of the table
        self.block1_target_pose = [
            np.random.uniform(0.04, 0.06),
            y_pose,
            0.74 + self.table_z_bias,
        ] + [1, 0, 0, 0]
        self.block2_target_pose = [
            np.random.uniform(0.12, 0.14),
            y_pose,
            0.74 + self.table_z_bias,
        ] + [1, 0, 0, 0]
        self.block3_target_pose = [
            np.random.uniform(0.20, 0.22),
            y_pose,
            0.74 + self.table_z_bias,
        ] + [1, 0, 0, 0]

    def play_once(self):
        # Pick and place each block to their target positions
        arm_tag1 = self.pick_and_place_block(self.block1, self.block1_target_pose)
        arm_tag2 = self.pick_and_place_block(self.block2, self.block2_target_pose)
        arm_tag3 = self.pick_and_place_block(self.block3, self.block3_target_pose)

        # Store information about the blocks and which arms were used
        self.info["info"] = {
            "{A}": "red block",
            "{B}": "green block",
            "{C}": "blue block",
            "{a}": arm_tag1,
            "{b}": arm_tag2,
            "{c}": arm_tag3,
        }
        return self.info

    def pick_and_place_block(self, block, target_pose=None):
        arm_tag = ArmTag("right")

        self.move(self.grasp_actor(block, arm_tag=arm_tag, pre_grasp_dis=0.09))

        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07))

        self.move(
            self.place_actor(
                block,
                target_pose=target_pose,
                arm_tag=arm_tag,
                functional_point_id=0,
                pre_dis=0.09,
                dis=0.02,
                constrain="align",
            ))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07, move_axis="arm"))

        return str(arm_tag)

    def check_success(self):
        block1_pose = self.block1.get_pose().p
        block2_pose = self.block2.get_pose().p
        block3_pose = self.block3.get_pose().p

        # Tighter x tolerance since targets are closer together on the right side
        eps = [0.06, 0.04]

        return (np.all(abs(block1_pose[:2] - block2_pose[:2]) < eps)
                and np.all(abs(block2_pose[:2] - block3_pose[:2]) < eps) and block1_pose[0] < block2_pose[0]
                and block2_pose[0] < block3_pose[0] and self.is_right_gripper_open())

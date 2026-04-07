import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import Image, CameraInfo
# from unitree_ros2_real import UnitreeRos2Real
from rclpy.qos import qos_profile_sensor_data

import os, sys
import os.path as osp
import json
import time
from collections import OrderedDict
import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Variable

# from rsl_rl import modules

import pyrealsense2 as rs
import cv2
import ros2_numpy as rnp
import random

from collections import deque

# if os.uname().machine in ["x86_64", "amd64"]:
#     sys.path.append(os.path.join(
#         os.path.dirname(os.path.abspath(__file__)),
#         "x86",
#     ))
# elif os.uname().machine == "aarch64":
#     sys.path.append(os.path.join(
#         os.path.dirname(os.path.abspath(__file__)),
#         "aarch64",
#     ))
# from crc_module import get_crc

import array

# from rsl_rl.modules import RecurrentDepthBackbone, DepthOnlyFCBackbone58x87

@torch.no_grad()
def resize2d(img, size):
    return (F.adaptive_avg_pool2d(Variable(img), size)).data


class VisualHandlerNode(Node):
    """ A wapper class for the realsense camera """
    def __init__(self,
            cfg: dict,
            cropping: list = [0, 0, 0, 0], # top, bottom, left, right
            rs_resolution: tuple = (480, 270), # width, height for the realsense camera)
            rs_fps: int= 30,
            depth_input_topic= "/camera/forward_depth",
            camera_info_topic= "/camera/camera_info",
            forward_depth_image_topic= "/forward_depth_image",
        ):
        super().__init__("depth_image")
        self.cfg = cfg
        self.cropping = cropping
        self.rs_resolution = rs_resolution
        self.rs_fps = rs_fps
        self.depth_input_topic = depth_input_topic
        self.camera_info_topic = camera_info_topic
        self.forward_depth_image_topic = forward_depth_image_topic


        self.parse_args()
        self.start_pipeline()
        self.start_ros_handlers()

        # debug
        # depth_data_sim = np.load('/home/unitree/Desktop/extreme_parkour_onboard/depth_image_random.npy')
        # depth_data_sim = np.load('/home/unitree/Desktop/extreme_parkour_onboard/depth_image_sim_336-11_flat.npy')
        # self.depth_data_sim = torch.from_numpy(depth_data_sim.astype(np.float32)).unsqueeze(0).unsqueeze(0)

    def parse_args(self):
        # self.output_resolution = self.cfg["depth"]["resized"]
        self.output_resolution = [58, 87]
        depth_range = [0.0, 2.0]
        # depth_range = [0.0, 2.0]
        # self.depth_range = depth_range
        self.depth_range = (depth_range[0], depth_range[1] * 1000) # [m] -> [mm]

    def start_pipeline(self):
        self.rs_pipeline = rs.pipeline()
        self.rs_config = rs.config()
        self.rs_config.enable_stream(
            rs.stream.depth,
            self.rs_resolution[0],
            self.rs_resolution[1],
            rs.format.z16,
            self.rs_fps,
        )
        self.rs_profile = self.rs_pipeline.start(self.rs_config)

        self.rs_align = rs.align(rs.stream.depth)

        # build rs builtin filters
        self.rs_decimation_filter = rs.decimation_filter()
        # self.rs_decimation_filter.set_option(rs.option.filter_magnitude, 6)
        self.rs_hole_filling_filter = rs.hole_filling_filter()
        self.rs_spatial_filter = rs.spatial_filter()
        self.rs_spatial_filter.set_option(rs.option.filter_magnitude, 5)
        self.rs_spatial_filter.set_option(rs.option.filter_smooth_alpha, 0.75)
        self.rs_spatial_filter.set_option(rs.option.filter_smooth_delta, 1)
        self.rs_spatial_filter.set_option(rs.option.holes_fill, 4)
        self.rs_temporal_filter = rs.temporal_filter()
        self.rs_temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.75)
        self.rs_temporal_filter.set_option(rs.option.filter_smooth_delta, 1)
        # using a list of filters to define the filtering order
        # self.rs_filters = [
        #     self.rs_decimation_filter,
        #     self.rs_hole_filling_filter,
        #     self.rs_spatial_filter,
        #     self.rs_temporal_filter,
        # ]

        decimation = rs.decimation_filter()
        spatial = rs.spatial_filter()
        hole_filling = rs.hole_filling_filter()

        self.rs_hole_filling_filter = rs.hole_filling_filter()
        self.rs_spatial_filter = rs.spatial_filter()
        self.rs_spatial_filter.set_option(rs.option.filter_magnitude, 5)
        self.rs_spatial_filter.set_option(rs.option.filter_smooth_alpha, 0.75)
        self.rs_spatial_filter.set_option(rs.option.filter_smooth_delta, 1)
        self.rs_spatial_filter.set_option(rs.option.holes_fill, 4)
        self.rs_temporal_filter = rs.temporal_filter()
        self.rs_temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.75)
        self.rs_temporal_filter.set_option(rs.option.filter_smooth_delta, 1)
        # using a list of filters to define the filtering order
        # self.rs_filters = [
        #     # self.rs_decimation_filter,
        #     self.rs_hole_filling_filter,
        #     self.rs_spatial_filter,
        #     self.rs_temporal_filter,
        # ]

        self.rs_filters = [
            # self.rs_decimation_filter,
            # decimation,
            spatial,
            # hole_filling,
        ]
    


    def start_ros_handlers(self):
        self.depth_input_pub = self.create_publisher(
            Image,
            self.depth_input_topic,
            1,
        )

        self.forward_depth_image_pub = self.create_publisher(
            Float32MultiArray,
            self.forward_depth_image_topic,
            1,
        )
        
        self.get_logger().info("ros handlers started")

    def publish_camera_info_callback(self):
        self.camera_info_msg.header.stamp = self.get_clock().now().to_msg()
        self.get_logger().info("camera info published", once= True)
        self.camera_info_pub.publish(self.camera_info_msg)

    def get_depth_frame(self):
        # read from pyrealsense2, preprocess and write the model embedding to the buffer
        # latency_range  = [0.08, 0.142]
        # rs_frame = self.rs_pipeline.wait_for_frames(int( latency_range[1] * 1000 )) # ms
        
        rs_frame = self.rs_pipeline.wait_for_frames()
        depth_frame = rs_frame.get_depth_frame()
        if not depth_frame:
            self.get_logger().error("No depth frame", throttle_duration_sec= 1)
            return
        
        for rs_filter in self.rs_filters:
            depth_frame = rs_filter.process(depth_frame)
        
        # colorizer = rs.colorizer()     
        # colorized_depth = np.asanyarray(colorizer.colorize(depth_frame).get_data())
        # try:
        #     cv2.imshow('final depth with decimation', colorized_depth)
        #     cv2.waitKey(1)
        # except Exception as e:
        #     self.get_logger().debug(f"imshow failed: {e}")

        raw_data = np.asanyarray(depth_frame.get_data())
        print("Raw depth data shape:", raw_data.shape)
        # print("Raw depth data sample:", raw_data[:2, :10])  # 打印左上角部分数据

        # print("Invalid values count (0):", np.sum(raw_data == 0))
        # print("Invalid values count (NaN):", np.sum(np.isnan(raw_data)))

        # print("Raw data dtype:", raw_data.dtype)

        depth_image_pyt = torch.from_numpy(np.asanyarray(depth_frame.get_data()).astype(np.float32)).unsqueeze(0)
        # depth_image_np = np.rot90(depth_image_np, k= 2) # k = 2 for rotate 90 degree twice   
        
        # # 转回 NumPy 格式
        # depth_image_np = depth_image_pyt[0].detach().cpu().numpy()  # 去掉 batch 维度，得到 (H, W)

        # # 可视化深度图
        # try:
        #     # 归一化到 0-255 范围以便显示
        #     depth_image_vis = (depth_image_np - np.min(depth_image_np)) / (np.ptp(depth_image_np) + 1e-6) * 255.0
        #     depth_image_vis = depth_image_vis.astype(np.uint8)

        #     # 显示图像
        #     cv2.imshow("Depth Image Visualization", depth_image_vis)
        #     cv2.waitKey(1)  # 非阻塞刷新
        # except Exception as e:
        #     print(f"Failed to visualize depth image: {e}")

        # apply torch filters
        depth_image_pyt = depth_image_pyt[:,
            self.cropping[0]: -self.cropping[1],
            self.cropping[2]: -self.cropping[3],
        ]

        # 创建掩码，过滤无效值
        # mask = depth_image_pyt > 0  # 有效值掩码
        # depth_image_pyt = depth_image_pyt * mask  # 将无效值置为 0 或其他值

        print(depth_image_pyt.size())

        # crop safely (处理 cropping 为 0 的情况)
        # y0 = self.cropping[0]
        # y1 = None if self.cropping[1] == 0 else -self.cropping[1]
        # x0 = self.cropping[2]
        # x1 = None if self.cropping[3] == 0 else -self.cropping[3]

        # depth_image_pyt = depth_image_pyt[y0:y1, x0:x1]
        # try:
        #     img_np = depth_image_pyt1[0].detach().cpu().numpy()  # (H, W)
        #     # 可选：掩掉 0（无效深度）以免影响归一化
        #     mask = (img_np > 0)
        #     if mask.any():
        #         vis = img_np.copy()
        #         vis[~mask] = np.nan
        #         # 用有效像素做归一化（避免无效值拉低对比度）
        #         vmin = np.nanmin(vis)
        #         vmax = np.nanmax(vis)
        #         if vmax > vmin:
        #             vis = (vis - vmin) / (vmax - vmin) * 255.0
        #         else:
        #             vis = np.zeros_like(vis)
        #     else:
        #         vis = np.zeros_like(img_np)
        #     vis = np.nan_to_num(vis).astype(np.uint8)
        #     cv2.imshow("depth_cropped", vis)
        #     cv2.waitKey(1)  # 非阻塞刷新
        # except Exception as e:
        #     # 在某些环境（比如没有 X server）cv2.imshow 会失败，捕获以免影响主循环
        #     self.get_logger().debug(f"depth imshow failed: {e}")

        depth_image_pyt = torch.clip(depth_image_pyt, self.depth_range[0], self.depth_range[1]) / (self.depth_range[1] - self.depth_range[0])
        depth_image_pyt = resize2d(depth_image_pyt, self.output_resolution)
        #depth_image_pyt[:, 0:10, :] = self.depth_range[1] / (self.depth_range[1] - self.depth_range[0])
        # publish the depth image input to ros topic
        self.get_logger().info("depth range: {}-{}".format(*self.depth_range), once= True)
        depth_input_data = (
            depth_image_pyt.detach().cpu().numpy() * (self.depth_range[1] - self.depth_range[0]) + self.depth_range[0]).astype(np.uint16)[0] # (h, w) unit [mm]
        # print('depth input data: ', depth_input_data.min(), depth_input_data.max())
        
        # try:
        #     # 归一化到 0-255 范围以便显示
        #     depth_image_vis = (depth_input_data - depth_input_data.min()) / (depth_input_data.ptp() + 1e-6) * 255.0
        #     depth_image_vis = depth_image_vis.astype(np.uint8)

        #     # 显示图像
        #     cv2.imshow("Depth Input Visualization", depth_image_vis)
        #     cv2.waitKey(1)  # 非阻塞刷新
        # except Exception as e:
        #     print(f"Failed to visualize depth input data: {e}")

        depth_image_pyt -= 0.5 # [-0.5, 0.5])

        #print("Before conversion:")
        #print("Min:", depth_input_data.min(), "Max:", depth_input_data.max())
        #print("First row:", depth_input_data[0, :])

        #depth_input_msg = rnp.msgify(Image, depth_input_data.astype(np.float32), encoding="32FC1")
        depth_input_msg = rnp.msgify(Image, depth_input_data, encoding="16UC1")
        # depth_image_vis = (depth_input_data - depth_input_data.min()) / (depth_input_data.ptp() + 1e-6) * 255.0
        # depth_image_vis = depth_image_vis.astype(np.uint8)
        # cv2.imshow("Depth Input Visualization", depth_image_vis)
        # cv2.waitKey(1)

        # 转回 NumPy 格式
        converted_data = rnp.numpify(depth_input_msg)

        # 打印调试信息
        # print("Converted data shape:", converted_data.shape)
        # print("Min:", converted_data.min(), "Max:", converted_data.max())
        # print("First row:", converted_data[0, :])

        # 可视化转换后的数据
        try:
            # 归一化到 0-255 范围以便显示
            depth_image_vis = (converted_data - converted_data.min()) / (converted_data.ptp() + 1e-6) * 255.0
            depth_image_vis = depth_image_vis.astype(np.uint8)

            # 显示图像
            cv2.imshow("Converted Depth Visualization", depth_image_vis)
            cv2.waitKey(1)  # 非阻塞刷新
        except Exception as e:
            print(f"Failed to visualize converted depth data: {e}")

        #depth_input_msg = rnp.msgify(Image, depth_input_data.astype(np.float32), encoding= "32FC1")
        depth_input_msg.header.stamp = self.get_clock().now().to_msg()
        depth_input_msg.header.frame_id = "d435_sim_depth_link"
        self.depth_input_pub.publish(depth_input_msg)
        self.get_logger().info("depth input published", once= True)

        return depth_image_pyt

    def publish_depth_data(self, depth_data):

        msg = Float32MultiArray()
        msg.data = depth_data.flatten().detach().cpu().numpy().tolist()

        self.forward_depth_image_pub.publish(msg)
        self.get_logger().info("depth data published", once= True)

    def start_main_loop_timer(self, duration):
        self.create_timer(
            duration,
            self.main_loop,
        )

    def main_loop(self):
        depth_image_pyt = self.get_depth_frame()
        if depth_image_pyt is not None:
            # depth_image_pyt = torch.zeros_like(depth_image_pyt) + 0.5
            # depth_image_pyt = self.depth_data_sim
            self.publish_depth_data(depth_image_pyt)
        else:
            self.get_logger().warn("One frame of depth latent if not acquired")

@torch.inference_mode()
def main(args):
    rclpy.init()

    assert args.logdir is not None, "Please provide a logdir"
    with open(osp.join(args.logdir, "config.json"), "r") as f:
        config_dict = json.load(f, object_pairs_hook= OrderedDict)
    print(config_dict)
        
    device = "cpu"
    # duration = config_dict["sensor"]["forward_camera"]["refresh_duration"] # in sec
    duration = 0.01 # duration

    visual_node = VisualHandlerNode(
        cfg= json.load(open(osp.join(args.logdir, "config.json"), "r")),
        cropping= [args.crop_top, args.crop_bottom, args.crop_left, args.crop_right],
        rs_resolution= (args.width, args.height),
        rs_fps= args.fps,
    )

    if args.loop_mode == "while":
        rclpy.spin_once(visual_node, timeout_sec= 0.)
        while rclpy.ok():
            main_loop_time = time.monotonic()
            visual_node.main_loop()
            rclpy.spin_once(visual_node, timeout_sec= 0.)
            time.sleep(max(0, duration - (time.monotonic() - main_loop_time)))
    elif args.loop_mode == "timer":
        visual_node.start_main_loop_timer(duration)
        rclpy.spin(visual_node)

    visual_node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument("--logdir", type= str, default= None, help= "The directory which contains the config.json and model_*.pt files")
    
    parser.add_argument("--height",
        type= int,
        default= 480,
        help= "The height of the realsense image",
    )
    parser.add_argument("--width",
        type= int,
        default= 640,
        help= "The width of the realsense image",
    )
    parser.add_argument("--fps",
        type= int,
        default= 30,
        help= "The fps request to the rs pipeline",
    )
    parser.add_argument("--crop_left",
        type= int,
        default= 40, # 28
        help= "num of pixel to crop in the original pyrealsense readings."
    )
    parser.add_argument("--crop_right",
        type= int,
        default= 40, # 36
        help= "num of pixel to crop in the original pyrealsense readings."
    )
    parser.add_argument("--crop_top",
        type= int,
        default= 20, # 48
        help= "num of pixel to crop in the original pyrealsense readings."
    )
    parser.add_argument("--crop_bottom",
        type= int,
        default= 20,
        help= "num of pixel to crop in the original pyrealsense readings."
    )
    parser.add_argument("--loop_mode", type= str, default= "timer",
        choices= ["while", "timer"],
        help= "Select which mode to run the main policy control iteration",
    )

    args = parser.parse_args()
    main(args)

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import Image, CameraInfo
# from unitree_ros2_real import UnitreeRos2Real
from rclpy.qos import qos_profile_sensor_data

import os, sys
import os.path as osp
import json
import torchvision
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

        self.resize_transform = torchvision.transforms.Resize(
            (58, 87),
            interpolation=torchvision.transforms.InterpolationMode.BICUBIC,
            antialias=True,
        )

        self.parse_args()
        self.start_pipeline()
        self.start_ros_handlers()

        # ========== 1. 初始化频率统计变量 ==========
        self.last_pub_time = None  # 上一次发布时间
        self.freq_history = []     # 最近10次频率记录（用于计算平均）
        self.pub_count = 0         # 发布次数计数
        # debug
        # depth_data_sim = np.load('/home/unitree/Desktop/extreme_parkour_onboard/depth_image_random.npy')
        # depth_data_sim = np.load('/home/unitree/Desktop/extreme_parkour_onboard/depth_image_sim_336-11_flat.npy')
        # self.depth_data_sim = torch.from_numpy(depth_data_sim.astype(np.float32)).unsqueeze(0).unsqueeze(0)

    def parse_args(self):
        # self.output_resolution = self.cfg["depth"]["resized"]
        self.output_resolution = [58, 87]
        depth_range = [0.15, 2.0]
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
            60,
        )
        self.rs_profile = self.rs_pipeline.start(self.rs_config)

        self.rs_align = rs.align(rs.stream.depth)

        # build rs builtin filters
        # self.rs_decimation_filter = rs.decimation_filter()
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
        
        rs_depth_to_disparity_filter = rs.disparity_transform(True)
        rs_diaparity_to_depth_filter = rs.disparity_transform(False)
        decimation = rs.decimation_filter()
        spatial = rs.spatial_filter()
        hole_filling = rs.hole_filling_filter()

        # self.rs_filters = [
        #     decimation,
        #     self.rs_hole_filling_filter,
        #     self.rs_spatial_filter,
        #     self.rs_temporal_filter,
        # ]
        self.rs_filters = [
            # self.rs_decimation_filter,
            # decimation,
            rs_depth_to_disparity_filter,
            spatial,
            hole_filling,
            self.rs_temporal_filter,
            rs_diaparity_to_depth_filter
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

    def visualize_inpaint_comparison(self, depth_before, depth_after, mask, window_name="Inpaint Effect"):
        """
        可视化 Inpaint 前后的对比
        Args:
            depth_before: 原始深度图 (numpy, float32 或 uint16)
            depth_after: 修复后的深度图 (numpy, float32 或 uint16)
            mask: 坏点掩码 (0/1 或 0/255)
            window_name: 窗口名称
        """
        import cv2
        import numpy as np

        # 1. 归一化函数：将深度值映射到 0-255 以便显示
        # 这里的 min_val/max_val 可以固定 (如 0.2m - 5.0m) 以获得稳定的颜色，
        # 也可以动态计算 (depth.min(), depth.max()) 以获得最大对比度。
        def to_8bit_color(depth_img):
            # 过滤掉无效值(0)来计算 max/min，防止0拉低整体亮度
            valid_pixels = depth_img[depth_img > 0.001]
            if len(valid_pixels) == 0:
                return np.zeros_like(depth_img, dtype=np.uint8)
            
            min_v, max_v = valid_pixels.min(), valid_pixels.max()
            # 归一化到 0-255
            norm_img = (depth_img - min_v) / (max_v - min_v + 1e-6) * 255.0
            norm_img = np.clip(norm_img, 0, 255).astype(np.uint8)
            # 应用伪彩色 (JET 是一种彩虹色，近处蓝/冷，远处红/热，非常适合看深度)
            return cv2.applyColorMap(norm_img, cv2.COLORMAP_JET)

        # 2. 生成可视化图像
        vis_before = to_8bit_color(depth_before)
        vis_after = to_8bit_color(depth_after)
        
        # Optional: 在 "Before" 图上把 Mask 区域标红，让你知道哪儿是空洞
        # mask > 0 的地方设为红色 (BGR: 0, 0, 255)
        vis_before[mask > 0] = [0, 0, 255] 

        # 3. 左右拼接
        combined = cv2.hconcat([vis_before, vis_after])

        # 4. 在图上写字
        cv2.putText(combined, "Before (Red=Holes)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(combined, "After (Inpainted)", (vis_before.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 5. 显示
        cv2.imshow(window_name, combined)
        cv2.waitKey(1) # 必须加这一行，否则窗口会卡死

    def get_depth_frame(self):
        # read from pyrealsense2, preprocess and write the model embedding to the buffer
        # latency_range  = [0.08, 0.142]
        # rs_frame = self.rs_pipeline.wait_for_frames(int( latency_range[1] * 1000 )) # ms
        
        rs_frame = self.rs_pipeline.wait_for_frames()
        depth_frame = rs_frame.get_depth_frame()
        if not depth_frame:
            self.get_logger().error("No depth frame", throttle_duration_sec= 1)
            return
        # print("111")
        for rs_filter in self.rs_filters:
            depth_frame = rs_filter.process(depth_frame)
        
        # 原始 彩色 深度图
        colorizer = rs.colorizer()     
        colorized_depth = np.asanyarray(colorizer.colorize(depth_frame).get_data())
        try:
            cv2.imshow('final depth with decimation', colorized_depth)
            cv2.waitKey(1)
        except Exception as e:
            self.get_logger().debug(f"imshow failed: {e}")

    

        # 3. [关键步骤] 转为 Numpy 数组进行 CPU 图像处理
        # 注意：此时单位通常是毫米 (mm)
        depth_image_np = np.asanyarray(depth_frame.get_data()).astype(np.float32)

        # 4. 裁剪 (在 Numpy 上进行)
        # self.cropping: [top, bottom, left, right]
        h, w = depth_image_np.shape
        crop_t, crop_b, crop_l, crop_r = self.cropping
        depth_image_np = depth_image_np[crop_t:h-crop_b, crop_l:w-crop_r]

        # === 准备 Inpaint ===
        # 备份一份"处理前"的数据用于对比
        depth_before = depth_image_np.copy()
        
        # 生成掩码
        mask = (depth_image_np > 7 * 1000).astype(np.uint8) # 这里的单位取决于你相机设置，如果是mm则需要调整
        mask |= (depth_image_np < 0.15 * 1000).astype(np.uint8)
        # 执行修复
        depth_image_np = cv2.inpaint(depth_image_np, mask, 3, cv2.INPAINT_NS)

        # === [插入] 可视化对比 ===
        # 这一步仅在调试时开启，正式运行时建议注释掉以提高速度
        if True: # debug 开关
            self.visualize_inpaint_comparison(depth_before, depth_image_np, mask)

        # 5. 空洞填充 (cv2.inpaint 只能处理 Numpy)
        # 注意：RealSense 原始数据中 0 表示无效/空洞。
        # 如果你的 self.depth_range 是 mm (如 150-2000)，这里的阈值应该相应调整
        # 假设你想修补 0 值或极小值：
        # mask = (depth_image_np < 0.15 * 1000).astype(np.uint8) # 0.15 对于 mm 单位来说几乎就是 0
        # # mask = (depth_image_np > 2 * 1000).astype(np.uint8)
        # # 使用 Navier-Stokes 算法修复空洞
        # depth_image_np = cv2.inpaint(depth_image_np, mask, 3, cv2.INPAINT_NS)

        # 6. 转为 PyTorch Tensor 并增加 Batch 维度 [1, H, W]
        depth_image_pyt = torch.from_numpy(depth_image_np).unsqueeze(0)
        
        clipped_depth = torch.clip(depth_image_pyt, self.depth_range[0], self.depth_range[1])
        depth_image_pyt = (clipped_depth - self.depth_range[0]) / (self.depth_range[1] - self.depth_range[0]) - 0.5
        # depth_image_pyt = self.resize_transform(depth_image_pyt)
        print(depth_image_pyt.max())
        print(depth_image_pyt.min())

        
    
        depth_image_pyt = resize2d(depth_image_pyt, self.output_resolution)
        
        # 6. Gaussian Blur: 最终平滑 (新增，固定参数)
        apply_gaussian_blur = True  # 是否应用高斯模糊
        gaussian_blur_kernel_size = 3  # 核大小(必须是奇数: 3, 5, 7...)
        gaussian_blur_sigma = 1.0  # 标准差(越大越模糊)
        if apply_gaussian_blur:
            k = gaussian_blur_kernel_size
            sigma = gaussian_blur_sigma
            # 缓存核，避免重复构建
            if (not hasattr(self, "_gaussian_kernel")
                or getattr(self, "_gaussian_kernel_size", None) != k
                or getattr(self, "_gaussian_sigma", None) != sigma):
                x = torch.arange(k, dtype=torch.float32, device=depth_image_pyt.device) - k // 2
                gauss_1d = torch.exp(-x ** 2 / (2 * sigma ** 2))
                gauss_1d = gauss_1d / gauss_1d.sum()
                gauss_2d = gauss_1d.unsqueeze(0) * gauss_1d.unsqueeze(1)
                self._gaussian_kernel = gauss_2d.view(1, 1, k, k)  # [1,1,k,k]
                self._gaussian_kernel_size = k
                self._gaussian_sigma = sigma
            
            # ========== 关键改动：替换零填充为边缘复制填充 ==========
            depth_4d = depth_image_pyt.unsqueeze(1)  # [1,1,H,W]
            # 步骤1：手动做边缘复制填充，填充宽度=核大小//2（和原padding宽度一致）
            pad_width = k // 2
            # replicate_pad：复制边缘像素填充，避免引入0值
            depth_4d_padded = torch.nn.functional.pad(
                depth_4d, 
                pad=(pad_width, pad_width, pad_width, pad_width),  # (左,右,上,下)填充宽度
                mode='replicate'  # 核心：边缘复制填充，替代默认的zero
            )
            # 步骤2：卷积时不再用padding（已手动pad），避免重复填充
            depth_image_pyt = torch.nn.functional.conv2d(
                depth_4d_padded, 
                self._gaussian_kernel, 
                padding=0,  # 改为0，因为已手动做了replicate pad
                groups=1
            ).squeeze(1)  # 回到 [1,H,W]
            # ========== 改动结束 ==========
            
            # print("apply_gaussian_blur")

        # publish the depth image input to ros topic
        self.get_logger().info("depth range: {}-{}".format(*self.depth_range), once= True)
        depth_input_data = (
            (0.5 + depth_image_pyt.detach().cpu().numpy()) * (self.depth_range[1] - self.depth_range[0]) + self.depth_range[0]).astype(np.uint16)[0] # (h, w) unit [mm]
        # print('depth input data: ', depth_input_data.min(), depth_input_data.max())
        

        # depth_image_pyt -= 0.5 # [-0.5, 0.5])


        #depth_input_msg = rnp.msgify(Image, depth_input_data.astype(np.float32), encoding="32FC1")
        depth_input_msg = rnp.msgify(Image, depth_input_data, encoding="16UC1")
        # 转回 NumPy 格式
        converted_data = rnp.numpify(depth_input_msg)

        # 可视化转换后的数据
        try:
            # 归一化到 0-255 范围以便显示
            depth_image_vis = (converted_data - converted_data.min()) / (converted_data.ptp() + 1e-6) * 255.0
            depth_image_vis = depth_image_vis.astype(np.uint8)

            # ===================== 3. 10倍放大（核心逻辑） =====================
            scale_factor = 8
            new_height = int(58 * scale_factor)
            new_width = int(87 * scale_factor)
            # print(f"原始尺寸：({58}, {87}) → 10倍放大后：({new_height}, {new_width})")

            # 双线性插值放大（cv2.resize尺寸参数是 (宽, 高)，注意顺序！）
            resized_depth_image = cv2.resize(
                depth_image_vis, 
                (new_width, new_height),
                interpolation=cv2.INTER_LINEAR
            )

            # 显示图像
            cv2.imshow("Converted Depth Visualization", resized_depth_image)
            cv2.waitKey(1)  # 非阻塞刷新
        except Exception as e:
            print(f"Failed to visualize converted depth data: {e}")

        #depth_input_msg = rnp.msgify(Image, depth_input_data.astype(np.float32), encoding= "32FC1")
        depth_input_msg.header.stamp = self.get_clock().now().to_msg()
        depth_input_msg.header.frame_id = "d435_sim_depth_link"
        self.depth_input_pub.publish(depth_input_msg)
        self.get_logger().info("depth input published", once= True)

        # ========== 2. 核心：计算发布频率并打印 ==========
        current_time = self.get_clock().now().nanoseconds / 1e9  # 转换为秒（高精度）
        if self.last_pub_time is not None:
            # 计算本次发布间隔（秒）
            pub_interval = current_time - self.last_pub_time
            # 计算瞬时频率（Hz），避免除以0
            instant_freq = 1.0 / pub_interval if pub_interval > 1e-6 else 0.0
            
            # 记录最近10次频率，用于计算平均
            self.freq_history.append(instant_freq)
            if len(self.freq_history) > 10:
                self.freq_history.pop(0)  # 只保留最近10次
            avg_freq = np.mean(self.freq_history) if self.freq_history else 0.0
            
            # 打印关键信息（用ROS日志，避免print）
            self.get_logger().info(
                f"发布统计 | 次数: {self.pub_count:3d} | 间隔: {pub_interval*1000:.2f}ms | 瞬时频率: {instant_freq:.2f}Hz | 最近10次平均: {avg_freq:.2f}Hz"
            )
        else:
            # 首次发布，仅初始化时间
            self.get_logger().info("首次发布，开始统计频率...")
        
        # 更新上一次发布时间和计数
        self.last_pub_time = current_time
        self.pub_count += 1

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
        default= 80, # 28
        help= "num of pixel to crop in the original pyrealsense readings."
    )
    parser.add_argument("--crop_right",
        type= int,
        default= 5, # 36
        help= "num of pixel to crop in the original pyrealsense readings."
    )
    parser.add_argument("--crop_top",
        type= int,
        default= 5, # 48
        help= "num of pixel to crop in the original pyrealsense readings."
    )
    parser.add_argument("--crop_bottom",
        type= int,
        default= 5,
        help= "num of pixel to crop in the original pyrealsense readings."
    )
    parser.add_argument("--loop_mode", type= str, default= "timer",
        choices= ["while", "timer"],
        help= "Select which mode to run the main policy control iteration",
    )

    args = parser.parse_args()
    main(args)

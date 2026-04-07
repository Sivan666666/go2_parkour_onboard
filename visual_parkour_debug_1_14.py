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

# ================= 新增：PyTorch版深度图空洞填充 =================
@torch.no_grad()
def inpaint_depth_torch(depth_map, kernel_size=5):
    """
    简单的基于卷积的空洞填充（Inpainting）。
    原理：用周围有效像素(>0)的平均值填充无效像素(0)。
    
    Args:
        depth_map: [B, 1, H, W] or [1, H, W] 原始深度图，0代表无效值
        kernel_size: 卷积核大小，越大填补范围越广，但边缘越模糊
    """
    if depth_map.dim() == 3:
        depth_map = depth_map.unsqueeze(0) # 确保是 [B, 1, H, W]
    
    # 1. 识别无效区域 (0值为无效)
    mask = (depth_map > 1e-3).float() # 有效像素为1，空洞为0
    
    # 2. 定义卷积核 (均值滤波)
    kernel = torch.ones(1, 1, kernel_size, kernel_size, device=depth_map.device)
    padding = kernel_size // 2
    
    # 3. 计算每个像素周围有效像素的数量
    # count: 周围有多少个非0的点
    valid_count = F.conv2d(mask, kernel, padding=padding, bias=None)
    
    # 4. 计算每个像素周围有效深度值的总和
    valid_sum = F.conv2d(depth_map * mask, kernel, padding=padding, bias=None)
    
    # 5. 计算平均值 (避免除以0)
    # 只有当周围有有效点时才计算平均值
    inpainted_val = valid_sum / (valid_count + 1e-6)
    
    # 6. 填充：仅在原始值为0 且 周围有有效值 的地方进行替换
    # 如果周围全是0（大洞），这一步可能还填不上，需要多级处理或依赖RS硬件滤波
    needs_fill = (depth_map < 1e-3) & (valid_count > 0)
    output = torch.where(needs_fill, inpainted_val, depth_map)
    
    return output
# ==============================================================

import torch
import torch.nn.functional as F

class DepthPreprocessor:
    def __init__(self, device='cuda', kernel_size=5):
        self.device = torch.device(device)
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        
        # === 1. 预先构建 Inpainting 卷积核 (放入 GPU) ===
        # 这是一个固定的全1矩阵，用于计算局部均值
        self.inpaint_kernel = torch.ones(
            (1, 1, kernel_size, kernel_size), 
            device=self.device, 
            dtype=torch.float32
        )
        
        # === 2. 预先构建 Gaussian Blur 卷积核 (放入 GPU) ===
        # 固定参数：k=3, sigma=1.0 (参考你的代码)
        k_gauss = 3
        sigma = 1.0
        x = torch.arange(k_gauss, dtype=torch.float32, device=self.device) - k_gauss // 2
        gauss_1d = torch.exp(-x ** 2 / (2 * sigma ** 2))
        gauss_1d = gauss_1d / gauss_1d.sum()
        self.gauss_kernel = (gauss_1d.unsqueeze(0) * gauss_1d.unsqueeze(1)).view(1, 1, k_gauss, k_gauss)
        self.gauss_padding = k_gauss // 2

    @torch.inference_mode()
    def process(self, depth_tensor_raw):
        """
        全 GPU 流水线：
        1. 确保数据在 CUDA
        2. Inpaint (空洞填充)
        3. Gaussian Blur (平滑)
        """
        # 1. 确保输入在 GPU 上
        if depth_tensor_raw.device != self.device:
            depth = depth_tensor_raw.to(self.device, non_blocking=True)
        else:
            depth = depth_tensor_raw

        # 确保维度是 4D: [Batch, Channel, Height, Width]
        # 输入通常是 [1, H, W] -> 变成 [1, 1, H, W]
        if depth.dim() == 3:
            depth = depth.unsqueeze(1) # 注意这里用 unsqueeze(1) 变成 [B, 1, H, W] 更符合语义，或者 unsqueeze(0) 变成 [1, C, H, W] 也可以
        
        # 强制确保是 4D [B, C, H, W] (例如 [1, 1, H, W])
        if depth.dim() == 3:
             depth = depth.unsqueeze(0)

        # ================= Step 1: Spatial Inpainting (GPU) =================
        # 标记有效像素 (非0为有效)
        mask = (depth > 1e-3).float()
        
        # 如果图像中没有空洞，直接跳过 (加速)
        if mask.min() < 0.5: 
            # [修正点] 直接在 4D 张量上进行 padding，不要再 unsqueeze(0) 了
            # replicate padding 支持 4D 输入 (pad last 2 dims)
            mask_padded = F.pad(mask, (self.padding,)*4, mode='replicate')
            depth_padded = F.pad(depth, (self.padding,)*4, mode='replicate')
            
            # 卷积计算 [B, C, H, W]
            valid_count = F.conv2d(mask_padded, self.inpaint_kernel)
            valid_sum = F.conv2d(depth_padded * mask_padded, self.inpaint_kernel)
            
            # 计算平均值 (防止除以0)
            inpainted_map = valid_sum / (valid_count + 1e-6)
            
            # 仅填充原始是空洞(0)且周围有数据的地方
            fill_mask = (depth < 1e-3) & (valid_count > 0)
            depth = torch.where(fill_mask, inpainted_map, depth)

        # ================= Step 2: Gaussian Blur (GPU) =================
        # [修正点] 同样直接在 4D 张量上操作
        depth_blur_padded = F.pad(depth, (self.gauss_padding,)*4, mode='replicate')
        
        # 卷积
        depth = F.conv2d(depth_blur_padded, self.gauss_kernel)

        # 如果输入是 [1, 1, H, W], 输出也是 [1, 1, H, W]
        # 根据你的 get_depth_frame 需要返回 [1, H, W]，所以 squeeze 掉 channel 维
        return depth.squeeze(1)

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

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.get_logger().info(f"Depth Processing Device: {device}")
        
        # 初始化处理器 (Kernel Size 5 对应论文中较好的填充效果)
        self.preprocessor = DepthPreprocessor(device=device, kernel_size=5)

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
        self.rs_spatial_filter.set_option(rs.option.filter_smooth_delta, 50)
        self.rs_spatial_filter.set_option(rs.option.holes_fill, 5)
        self.rs_temporal_filter = rs.temporal_filter()
        self.rs_temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.75)
        self.rs_temporal_filter.set_option(rs.option.filter_smooth_delta, 1)
        # using a list of filters to define the filtering order
        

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
            self.rs_spatial_filter,
            hole_filling,
            self.rs_temporal_filter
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

    

        # depth_image_pyt = torch.from_numpy(np.asanyarray(depth_frame.get_data()).astype(np.float32)).unsqueeze(0)

        # 2. 转换为 Numpy
        depth_numpy = np.asanyarray(depth_frame.get_data()).astype(np.float32)

        # 3. Crop (在 Numpy 阶段做裁剪更快，减少传给 GPU 的数据量)
        h, w = depth_numpy.shape
        crop_t, crop_b, crop_l, crop_r = self.cropping
        depth_numpy = depth_numpy[crop_t:h-crop_b, crop_l:w-crop_r]

        # === 4. 核心优化：立即转为 Tensor 并移至 GPU ===
        # [1, H, W]
        depth_tensor = torch.from_numpy(depth_numpy).unsqueeze(0)
        
        # !!! 调用优化的处理器 (自动处理 .to(cuda), Inpaint, Blur) !!!
        depth_tensor = self.preprocessor.process(depth_tensor)

        # === 5. Clip 和 Normalize (全部在 GPU 上进行) ===
        # 此时 depth_tensor 已经在 GPU 上了，计算非常快
        depth_tensor = torch.clip(depth_tensor, self.depth_range[0], self.depth_range[1])
        depth_tensor = (depth_tensor - self.depth_range[0]) / (self.depth_range[1] - self.depth_range[0]) - 0.5

        # === 6. Resize (使用 GPU) ===
        # 使用 interpolate 代替 adaptive_avg_pool2d，速度差不多但更灵活
        # [1, H, W] -> [1, 1, H, W] -> Resize -> [1, H, W]
        depth_tensor = F.interpolate(
            depth_tensor.unsqueeze(0), 
            size=self.output_resolution, 
            mode='bicubic', 
            align_corners=False
        ).squeeze(0)
        # # apply torch filters
        # depth_image_pyt = depth_image_pyt[:,
        #     self.cropping[0]: -self.cropping[1],
        #     self.cropping[2]: -self.cropping[3],
        # ]

        # # ==================== [核心修改] 开始 ====================
        # # 5. 软件级空洞填充 (Depth Inpainting)
        # # 必须在 Clip 之前做！因为 Clip 会把 0 (空洞) 变成 0.15 (障碍物)，导致填充失效。
        # # 我们可以运行两次以填充较大的洞
        # # depth_image_pyt = inpaint_depth_torch(depth_image_pyt, kernel_size=11)
        # # 如果洞很大，可以解除下面这行的注释再跑一次
        # # depth_image_pyt = inpaint_depth_torch(depth_image_pyt, kernel_size=5)
        # # ==================== [核心修改] 结束 ====================
        # # print(depth_image_pyt.size())

        
        
        # clipped_depth = torch.clip(depth_image_pyt, self.depth_range[0], self.depth_range[1])
        
        # # # ====== 新增：空洞和边缘噪声处理 ======
        # # # 1. 创建有效深度掩码 (0=空洞, 1=有效深度)
        # # valid_mask = (clipped_depth > self.depth_range[0] + 1e-3).float()
        
        # # # 2. 形态学边缘检测 (保留物体边界)
        # # edge_kernel = torch.tensor([
        # #     [-1, -1, -1],
        # #     [-1,  8, -1],
        # #     [-1, -1, -1]
        # # ], dtype=torch.float32, device=clipped_depth.device).view(1, 1, 3, 3)
        
        # # # 应用边缘检测 (保留原始边缘结构)
        # # edges = F.conv2d(
        # #     clipped_depth.unsqueeze(0),  # [1,1,H,W]
        # #     edge_kernel,
        # #     padding=1
        # # ).squeeze(0)
        # # edge_mask = (edges.abs() > 0.05 * (self.depth_range[1] - self.depth_range[0])).float()
        
        # # # 3. 空洞填充 (优先使用非边缘区域的邻近点)
        # # filled_depth = clipped_depth.clone()
        # # hole_mask = 1 - valid_mask  # 1=空洞区域
        
        # # # 迭代填充 (最多3层，确保实时性)
        # # for _ in range(3):
        # #     # 计算空洞区域周围的有效深度平均值
        # #     neighbor_sum = F.conv2d(
        # #         filled_depth.unsqueeze(0) * valid_mask.unsqueeze(0),
        # #         torch.ones(1, 1, 3, 3, device=clipped_depth.device),
        # #         padding=1
        # #     ).squeeze(0)
            
        # #     neighbor_count = F.conv2d(
        # #         valid_mask.unsqueeze(0),
        # #         torch.ones(1, 1, 3, 3, device=clipped_depth.device),
        # #         padding=1
        # #     ).squeeze(0)
            
        # #     # 只在空洞区域更新 (避免覆盖有效数据)
        # #     update_mask = (neighbor_count > 0) & (hole_mask > 0)
        # #     filled_depth = torch.where(
        # #         update_mask,
        # #         neighbor_sum / (neighbor_count + 1e-8),
        # #         filled_depth
        # #     )
            
        # #     # 更新有效掩码
        # #     valid_mask = (filled_depth > self.depth_range[0] + 1e-3).float()
        # #     hole_mask = 1 - valid_mask
        
        # # # 4. 边缘保护 (防止空洞填充模糊物体边界)
        # # # 对边缘区域使用更保守的填充策略
        # # edge_hole_mask = hole_mask * edge_mask
        # # if edge_hole_mask.sum() > 0:
        # #     # 边缘空洞只使用非边缘邻近点填充
        # #     non_edge_mask = 1 - edge_mask
        # #     neighbor_sum = F.conv2d(
        # #         filled_depth.unsqueeze(0) * non_edge_mask.unsqueeze(0),
        # #         torch.ones(1, 1, 3, 3, device=clipped_depth.device),
        # #         padding=1
        # #     ).squeeze(0)
            
        # #     neighbor_count = F.conv2d(
        # #         non_edge_mask.unsqueeze(0),
        # #         torch.ones(1, 1, 3, 3, device=clipped_depth.device),
        # #         padding=1
        # #     ).squeeze(0)
            
        # #     edge_update = neighbor_sum / (neighbor_count + 1e-8)
        # #     filled_depth = torch.where(
        # #         edge_hole_mask > 0,
        # #         edge_update,
        # #         filled_depth
        # #     )
        
        # # # 5. 边缘锐化 (恢复被模糊的边界)
        # # sharpened_depth = clipped_depth + 0.5 * (clipped_depth - F.conv2d(
        # #     clipped_depth.unsqueeze(0),
        # #     torch.ones(1, 1, 3, 3, device=clipped_depth.device)/9,
        # #     padding=1
        # # ).squeeze(0))
        # # filled_depth = torch.where(
        # #     edge_mask > 0,
        # #     sharpened_depth,
        # #     filled_depth
        # # )
        
        # depth_image_pyt = (clipped_depth - self.depth_range[0]) / (self.depth_range[1] - self.depth_range[0]) - 0.5
        # # depth_image_pyt = self.resize_transform(depth_image_pyt)
        # print(depth_image_pyt.max())
        # print(depth_image_pyt.min())

    
        # depth_image_pyt = resize2d(depth_image_pyt, self.output_resolution)
        
        # # 8. Gaussian Blur: 最终平滑
        # apply_gaussian_blur = True 
        # gaussian_blur_kernel_size = 7 
        # gaussian_blur_sigma = 5.0 
        
        # if apply_gaussian_blur:
        #     k = gaussian_blur_kernel_size
        #     sigma = gaussian_blur_sigma
            
        #     # 1. 检查并确保输入是 3D [1, H, W]
        #     # 如果之前的步骤导致它变成了 2D [H, W] 或 4D [1, 1, H, W]，这里做个防御性修正
        #     if depth_image_pyt.dim() == 2:
        #         depth_image_pyt = depth_image_pyt.unsqueeze(0) # [H, W] -> [1, H, W]
        #     elif depth_image_pyt.dim() == 4:
        #         depth_image_pyt = depth_image_pyt.squeeze(0)   # [1, 1, H, W] -> [1, H, W]

        #     # 2. 构建高斯核 (保持不变)
        #     if (not hasattr(self, "_gaussian_kernel")
        #         or getattr(self, "_gaussian_kernel_size", None) != k
        #         or getattr(self, "_gaussian_sigma", None) != sigma):
        #         x = torch.arange(k, dtype=torch.float32, device=depth_image_pyt.device) - k // 2
        #         gauss_1d = torch.exp(-x ** 2 / (2 * sigma ** 2))
        #         gauss_1d = gauss_1d / gauss_1d.sum()
        #         gauss_2d = gauss_1d.unsqueeze(0) * gauss_1d.unsqueeze(1)
        #         self._gaussian_kernel = gauss_2d.view(1, 1, k, k)
        #         self._gaussian_kernel_size = k
        #         self._gaussian_sigma = sigma
            
        #     # 3. [修复点] 在 3D 状态下进行填充，兼容性更好
        #     # 输入: [1, H, W], 输出: [1, H+pad, W+pad]
        #     pad_width = k // 2
        #     try:
        #         depth_padded = torch.nn.functional.pad(
        #             depth_image_pyt, 
        #             pad=(pad_width, pad_width, pad_width, pad_width), 
        #             mode='replicate'
        #         )
        #     except NotImplementedError:
        #         # 如果 replicate 仍然报错，回退到 reflect 模式 (通常更稳定)
        #         depth_padded = torch.nn.functional.pad(
        #             depth_image_pyt, 
        #             pad=(pad_width, pad_width, pad_width, pad_width), 
        #             mode='reflect'
        #         )

        #     # 4. 升维卷积
        #     # [1, H, W] -> [1, 1, H, W]
        #     depth_4d_padded = depth_padded.unsqueeze(0) 
            
        #     depth_image_pyt = torch.nn.functional.conv2d(
        #         depth_4d_padded, 
        #         self._gaussian_kernel, 
        #         padding=0, 
        #         groups=1
        #     ).squeeze(0) # 卷积后结果 [1, 1, H, W] -> squeeze -> [1, H, W]

        # publish the depth image input to ros topic
        self.get_logger().info("depth range: {}-{}".format(*self.depth_range), once= True)
        depth_input_data = (
            (0.5 + depth_tensor.detach().cpu().numpy()) * (self.depth_range[1] - self.depth_range[0]) + self.depth_range[0]).astype(np.uint16)[0] # (h, w) unit [mm]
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

        return depth_tensor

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
        default= 60,
        help= "The fps request to the rs pipeline",
    )
    parser.add_argument("--crop_left",
        type= int,
        default= 60, # 28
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

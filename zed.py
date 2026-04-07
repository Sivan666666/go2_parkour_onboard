import pyzed.sl as sl
 
def get_zed_camera_model():
    # 创建ZED相机对象
    zed = sl.Camera()
 
    # 设置相机初始化参数
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD1080
    init_params.camera_fps = 30
 
    # 打开相机
    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"相机打开失败: {err}")
        return
 
    # 获取相机信息
    camera_info = zed.get_camera_information()
    
    # 打印相机型号
    print(f"相机型号: {camera_info.camera_model}")
    
    # 关闭相机
    zed.close()
 
if __name__ == "__main__":
    get_zed_camera_model()